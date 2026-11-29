"""AetherCompute: State Streaming & Checkpoint Models.

Data structures for low-latency in-memory state migration across cloud GPU nodes.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class TensorMeta(BaseModel):
    name: str
    shape: List[int]
    dtype: str
    num_bytes: int
    offset: int


class CheckpointHeader(BaseModel):
    job_id: str
    epoch: int
    step: int
    total_uncompressed_bytes: int
    total_chunks: int
    compression_algorithm: str = "zstd"
    compression_level: int = 3
    checksum: str
    timestamp: float = Field(default_factory=time.time)
    extra_metadata: Dict[str, Any] = Field(default_factory=dict)


class StreamChunk(BaseModel):
    chunk_index: int
    total_chunks: int
    is_last: bool
    payload_size: int
    crc32: int
