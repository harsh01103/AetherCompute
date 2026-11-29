"""AetherCompute: Zero-Downtime Inter-Node State Streaming Transport.

Transfers compressed checkpoint chunks across nodes over high-throughput async TCP sockets.
"""

from __future__ import annotations

import asyncio
import json
import struct
from typing import Any, Callable, Dict, Optional
from loguru import logger

from core.checkpoint_streamer.models import CheckpointHeader
from core.checkpoint_streamer.serializer import FastStateSerializer


class StateSenderClient:
    """Sends compressed state from the evicting node to the target pre-warmed node."""

    def __init__(self, target_host: str, target_port: int = 8555):
        self.target_host = target_host
        self.target_port = target_port

    async def send_state(
        self,
        header: CheckpointHeader,
        compressed_bytes: bytes,
        serializer: FastStateSerializer,
    ) -> bool:
        logger.info(f"[Transport] Connecting to target node at {self.target_host}:{self.target_port}...")
        reader, writer = await asyncio.open_connection(self.target_host, self.target_port)
        try:
            # 1. Send Header length (4 bytes) + Header JSON
            header_json = header.model_dump_json().encode("utf-8")
            writer.write(struct.pack("!I", len(header_json)))
            writer.write(header_json)
            await writer.drain()

            # 2. Stream Chunks: [chunk_idx (4B)][is_last (1B)][chunk_len (4B)][chunk_data]
            for idx, chunk, is_last in serializer.chunk_payload(compressed_bytes):
                writer.write(struct.pack("!?II", is_last, idx, len(chunk)))
                writer.write(chunk)
                await writer.drain()

            # 3. Read Ack
            ack_raw = await reader.readexactly(4)
            ack_code = struct.unpack("!I", ack_raw)[0]
            if ack_code == 200:
                logger.info(f"[Transport] Successfully streamed {len(compressed_bytes) / 1e6:.2f}MB to target node!")
                return True
            else:
                logger.error(f"[Transport] Target node returned failure code: {ack_code}")
                return False
        finally:
            writer.close()
            await writer.wait_closed()


class StateReceiverServer:
    """Runs on the pre-warmed target node to receive and rehydrate incoming model state."""

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 8555,
        on_state_received: Optional[Callable[[CheckpointHeader, Dict[str, Any]], None]] = None,
    ):
        self.host = host
        self.port = port
        self.on_state_received = on_state_received
        self.serializer = FastStateSerializer()
        self.server: Optional[asyncio.Server] = None
        self.last_received_header: Optional[CheckpointHeader] = None
        self.last_received_state: Optional[Dict[str, Any]] = None

    async def handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        client_addr = writer.get_extra_info("peername")
        logger.info(f"[Receiver] Inbound migration connection from {client_addr}")
        try:
            # 1. Read Header
            header_len_raw = await reader.readexactly(4)
            header_len = struct.unpack("!I", header_len_raw)[0]
            header_bytes = await reader.readexactly(header_len)
            header = CheckpointHeader.model_validate_json(header_bytes.decode("utf-8"))
            self.last_received_header = header

            logger.info(f"[Receiver] Ingesting Job {header.job_id} (Epoch {header.epoch}, Step {header.step})...")

            # 2. Read Chunks
            chunks = []
            is_last = False
            while not is_last:
                meta_raw = await reader.readexactly(9)  # 1B is_last, 4B idx, 4B len
                is_last, idx, chunk_len = struct.unpack("!?II", meta_raw)
                chunk_data = await reader.readexactly(chunk_len)
                chunks.append(chunk_data)

            # Reassemble
            all_compressed = b"".join(chunks)
            state_dict = self.serializer.decompress_and_deserialize(header, all_compressed)
            self.last_received_state = state_dict

            # Send Ack
            writer.write(struct.pack("!I", 200))
            await writer.drain()

            if self.on_state_received:
                self.on_state_received(header, state_dict)

            logger.info(f"[Receiver] Migration complete! State successfully rehydrated for Job {header.job_id}")
        except Exception as e:
            logger.error(f"[Receiver] Error during state ingestion: {e}")
            try:
                writer.write(struct.pack("!I", 500))
                await writer.drain()
            except Exception:
                pass
        finally:
            writer.close()
            await writer.wait_closed()

    async def start(self) -> None:
        self.server = await asyncio.start_server(self.handle_client, self.host, self.port)
        logger.info(f"[Receiver] State Receiver listening on {self.host}:{self.port}")

    async def stop(self) -> None:
        if self.server:
            self.server.close()
            await self.server.wait_closed()
            logger.info("[Receiver] State Receiver stopped.")
