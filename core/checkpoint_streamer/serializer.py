"""AetherCompute: Ultra-Fast State Serializer with Zstandard Streaming.

Designed for sub-30-second live migration of deep learning model weights,
optimizer state moments, and training progression metrics.
"""

from __future__ import annotations

import io
import pickle
import time
import zlib
from typing import Any, Dict, Generator, Tuple
from loguru import logger
import zstandard as zstd

from core.checkpoint_streamer.models import CheckpointHeader


class FastStateSerializer:
    """Serializes and compresses deep learning model states at memory-bus speeds."""

    def __init__(self, compression_level: int = 3, chunk_size_bytes: int = 4 * 1024 * 1024):
        self.compression_level = compression_level
        self.chunk_size_bytes = chunk_size_bytes
        self.cctx = zstd.ZstdCompressor(level=compression_level, threads=-1)
        self.dctx = zstd.ZstdDecompressor()

    def serialize_and_compress(
        self,
        job_id: str,
        epoch: int,
        step: int,
        state_dict: Dict[str, Any],
        extra_meta: Dict[str, Any] = None,
    ) -> Tuple[CheckpointHeader, bytes, float]:
        """Serialize state dict and compress into high-density payload.

        Returns (header, compressed_bytes, elapsed_seconds).
        """
        start = time.perf_counter()

        # Phase 1: In-memory serialization
        buf = io.BytesIO()
        pickle.dump(state_dict, buf, protocol=pickle.HIGHEST_PROTOCOL)
        raw_bytes = buf.getvalue()
        raw_len = len(raw_bytes)

        # Phase 2: High-speed Zstandard compression
        compressed_bytes = self.cctx.compress(raw_bytes)
        comp_len = len(compressed_bytes)

        elapsed = time.perf_counter() - start
        throughput_mb = (raw_len / (1024 * 1024)) / max(0.0001, elapsed)

        crc = format(zlib.crc32(compressed_bytes), "08x")

        chunks_count = (comp_len + self.chunk_size_bytes - 1) // self.chunk_size_bytes

        header = CheckpointHeader(
            job_id=job_id,
            epoch=epoch,
            step=step,
            total_uncompressed_bytes=raw_len,
            total_chunks=chunks_count,
            compression_algorithm="zstd",
            compression_level=self.compression_level,
            checksum=crc,
            timestamp=time.time(),
            extra_metadata=extra_meta or {},
        )

        logger.info(
            f"[Serializer] Serialized {raw_len / 1e6:.2f}MB -> {comp_len / 1e6:.2f}MB "
            f"({(1.0 - (comp_len / raw_len)) * 100:.1f}% ratio) in {elapsed * 1000:.1f}ms "
            f"({throughput_mb:.1f} MB/s)"
        )
        return header, compressed_bytes, elapsed

    def decompress_and_deserialize(self, header: CheckpointHeader, compressed_bytes: bytes) -> Dict[str, Any]:
        """Decompresses and rehydrates state dict with CRC32 integrity verification."""
        start = time.perf_counter()
        
        # Verify integrity
        crc = format(zlib.crc32(compressed_bytes), "08x")
        if crc != header.checksum:
            raise ValueError(f"Integrity check failed: expected CRC {header.checksum}, got {crc}")

        # Decompress
        raw_bytes = self.dctx.decompress(compressed_bytes, max_output_size=header.total_uncompressed_bytes * 2)
        
        # Deserialize
        state_dict = pickle.loads(raw_bytes)
        elapsed = time.perf_counter() - start

        logger.info(
            f"[Serializer] Decompressed {len(compressed_bytes) / 1e6:.2f}MB -> {len(raw_bytes) / 1e6:.2f}MB "
            f"in {elapsed * 1000:.1f}ms"
        )
        return state_dict

    def chunk_payload(self, compressed_bytes: bytes) -> Generator[Tuple[int, bytes, bool], None, None]:
        """Yields pipelined chunks (index, bytes, is_last) for async socket transport."""
        total_len = len(compressed_bytes)
        offset = 0
        idx = 0
        while offset < total_len:
            end = min(offset + self.chunk_size_bytes, total_len)
            chunk = compressed_bytes[offset:end]
            is_last = (end == total_len)
            yield idx, chunk, is_last
            offset = end
            idx += 1
