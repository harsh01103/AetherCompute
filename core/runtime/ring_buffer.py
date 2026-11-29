"""AetherCompute: Non-blocking NVMe/Disk Ring Buffer with Atomic Checkpoints.

Provides zero-corruption state persistence using rotating slots and atomic rename
operations (file.tmp -> file.zst). Prevents checkpoint corruption if a cloud node
is abruptly terminated mid-write by spot eviction.
"""

from __future__ import annotations

import glob
import io
import os
import pickle
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from loguru import logger
import zstandard as zstd


class CheckpointMeta:
    def __init__(
        self,
        job_id: str,
        epoch: int,
        step: int,
        uncompressed_bytes: int,
        compressed_bytes: int,
        checksum: str,
        timestamp: float,
        file_path: str,
    ):
        self.job_id = job_id
        self.epoch = epoch
        self.step = step
        self.uncompressed_bytes = uncompressed_bytes
        self.compressed_bytes = compressed_bytes
        self.checksum = checksum
        self.timestamp = timestamp
        self.file_path = file_path

    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "epoch": self.epoch,
            "step": self.step,
            "uncompressed_bytes": self.uncompressed_bytes,
            "compressed_bytes": self.compressed_bytes,
            "compression_ratio": round((1.0 - (self.compressed_bytes / max(1, self.uncompressed_bytes))) * 100, 1),
            "checksum": self.checksum,
            "timestamp": self.timestamp,
            "file_path": self.file_path,
        }


class NVMERingBuffer:
    """Manages a bounded ring buffer of Zstandard-compressed checkpoints on local NVMe storage."""

    def __init__(
        self,
        checkpoint_dir: str = "./checkpoints",
        max_snapshots: int = 3,
        compression_level: int = 3,
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.max_snapshots = max_snapshots
        self.compression_level = compression_level
        self.cctx = zstd.ZstdCompressor(level=compression_level, threads=-1)
        self.dctx = zstd.ZstdDecompressor()

    def save_checkpoint_atomic(
        self,
        job_id: str,
        epoch: int,
        step: int,
        state_dict: Dict[str, Any],
    ) -> CheckpointMeta:
        """Serializes and writes state atomically to avoid corrupt checkpoints during eviction.

        1. Serialize state dict to bytes.
        2. Compress using multi-threaded Zstandard.
        3. Write to temporary file (.tmp).
        4. Atomic rename to target .zst file.
        5. Evict oldest snapshot if count exceeds max_snapshots.
        """
        start_time = time.perf_counter()

        # Phase 1: Serialize
        buf = io.BytesIO()
        pickle.dump(state_dict, buf, protocol=pickle.HIGHEST_PROTOCOL)
        raw_bytes = buf.getvalue()
        raw_len = len(raw_bytes)

        # Phase 2: Compress
        compressed_bytes = self.cctx.compress(raw_bytes)
        comp_len = len(compressed_bytes)
        crc = format(zlib.crc32(compressed_bytes), "08x")

        # Phase 3: Atomic write (.tmp -> .zst)
        filename = f"ckpt_{job_id}_ep{epoch:04d}_step{step:07d}_{crc[:6]}.zst"
        final_path = self.checkpoint_dir / filename
        tmp_path = self.checkpoint_dir / f"{filename}.tmp"

        with open(tmp_path, "wb") as f:
            # Format: [CRC32: 8 bytes ascii][Raw length: 8 bytes unsigned int][Compressed payload]
            f.write(crc.encode("ascii"))
            f.write(raw_len.to_bytes(8, byteorder="big"))
            f.write(compressed_bytes)
            f.flush()
            os.fsync(f.fileno())

        # Atomic replacement ensures partial writes are never observed
        os.replace(tmp_path, final_path)

        meta = CheckpointMeta(
            job_id=job_id,
            epoch=epoch,
            step=step,
            uncompressed_bytes=raw_len,
            compressed_bytes=comp_len,
            checksum=crc,
            timestamp=time.time(),
            file_path=str(final_path),
        )

        elapsed = time.perf_counter() - start_time
        logger.info(
            f"[RingBuffer] Saved checkpoint step {step}: {raw_len / 1e6:.1f}MB -> "
            f"{comp_len / 1e6:.1f}MB in {elapsed * 1000:.1f}ms (atomic commit: {filename})"
        )

        # Phase 4: Enforce bounded ring buffer size
        self._purge_old_snapshots(job_id)

        return meta

    def _extract_step_key(self, path: Path) -> Tuple[int, float]:
        """Extracts (step, mtime) from checkpoint filename for deterministic ordering."""
        for part in path.stem.split("_"):
            if part.startswith("step"):
                try:
                    return (int(part[4:]), os.path.getmtime(path))
                except ValueError:
                    pass
        return (0, os.path.getmtime(path))

    def load_latest_checkpoint(self, job_id: str) -> Optional[Tuple[Dict[str, Any], CheckpointMeta]]:
        """Finds and verifies the latest valid checkpoint in the ring buffer."""
        candidates = sorted(
            self.checkpoint_dir.glob(f"ckpt_{job_id}_*.zst"),
            key=self._extract_step_key,
            reverse=True,
        )

        for path in candidates:
            try:
                with open(path, "rb") as f:
                    stored_crc = f.read(8).decode("ascii")
                    raw_len = int.from_bytes(f.read(8), byteorder="big")
                    compressed_payload = f.read()

                # Verify integrity
                actual_crc = format(zlib.crc32(compressed_payload), "08x")
                if actual_crc != stored_crc:
                    logger.warning(f"[RingBuffer] Corrupt checkpoint detected at {path}, skipping...")
                    continue

                # Decompress
                raw_bytes = self.dctx.decompress(compressed_payload, max_output_size=raw_len * 2)
                state_dict = pickle.loads(raw_bytes)

                meta = CheckpointMeta(
                    job_id=job_id,
                    epoch=state_dict.get("epoch", 0),
                    step=state_dict.get("step", 0),
                    uncompressed_bytes=raw_len,
                    compressed_bytes=len(compressed_payload),
                    checksum=actual_crc,
                    timestamp=os.path.getmtime(path),
                    file_path=str(path),
                )
                logger.info(f"[RingBuffer] Successfully restored latest verified checkpoint: {path.name}")
                return state_dict, meta
            except Exception as e:
                logger.error(f"[RingBuffer] Failed reading checkpoint {path}: {e}")
                continue

        return None

    def _purge_old_snapshots(self, job_id: str) -> None:
        """Removes older checkpoints keeping only the last `max_snapshots`."""
        snapshots = sorted(
            self.checkpoint_dir.glob(f"ckpt_{job_id}_*.zst"),
            key=self._extract_step_key,
            reverse=True,
        )
        if len(snapshots) > self.max_snapshots:
            for old_file in snapshots[self.max_snapshots:]:
                try:
                    old_file.unlink()
                    logger.debug(f"[RingBuffer] Purged old snapshot: {old_file.name}")
                except Exception as e:
                    logger.warning(f"[RingBuffer] Error deleting old snapshot {old_file}: {e}")
