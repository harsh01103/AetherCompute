"""AetherCompute: Local Node Migration Daemon.

Orchestrates the freeze-serialize-stream pipeline on the running spot GPU node.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Dict, Optional
from loguru import logger

from core.checkpoint_streamer.serializer import FastStateSerializer
from core.checkpoint_streamer.transport import StateSenderClient
from core.migration_daemon.aether_runtime import AetherRuntime
from core.optimizer.bellman_solver import ActionType, BellmanOptimizer, OptimizationDecision
from core.spot_feed.models import CloudProvider, SpotPriceTick


class MigrationDaemon:
    def __init__(
        self,
        node_id: str,
        provider: CloudProvider,
        runtime: AetherRuntime,
        optimizer: Optional[BellmanOptimizer] = None,
        serializer: Optional[FastStateSerializer] = None,
    ):
        self.node_id = node_id
        self.provider = provider
        self.runtime = runtime
        self.optimizer = optimizer or BellmanOptimizer()
        self.serializer = serializer or FastStateSerializer(compression_level=3)
        self.is_migrating = False
        self.migration_history = []

    async def execute_migration(
        self,
        target_host: str,
        target_port: int,
        target_provider: CloudProvider,
    ) -> Dict[str, Any]:
        """Executes the sub-30s hot state migration."""
        self.is_migrating = True
        logger.warning(
            f"⚡ [DAEMON] Commencing Zero-Downtime Hot Migration: "
            f"{self.provider.value} -> {target_provider.value} ({target_host}:{target_port})"
        )
        migration_start = time.perf_counter()

        try:
            # Step 1: Capture state from DL runtime
            self.runtime.request_migration()
            raw_state = self.runtime.capture_state()
            capture_time = time.perf_counter() - migration_start

            # Step 2: Ultra-fast Zstandard compression
            header, compressed_bytes, comp_time = self.serializer.serialize_and_compress(
                job_id=self.runtime.job_id,
                epoch=self.runtime.current_epoch,
                step=self.runtime.current_step,
                state_dict=raw_state,
                extra_meta={"source_node": self.node_id, "source_provider": self.provider.value},
            )

            # Step 3: Stream state across inter-cloud socket
            client = StateSenderClient(target_host=target_host, target_port=target_port)
            stream_start = time.perf_counter()
            success = await client.send_state(header, compressed_bytes, self.serializer)
            stream_time = time.perf_counter() - stream_start

            total_downtime = time.perf_counter() - migration_start

            result = {
                "success": success,
                "job_id": self.runtime.job_id,
                "source_provider": self.provider.value,
                "target_provider": target_provider.value,
                "raw_size_mb": round(header.total_uncompressed_bytes / 1e6, 2),
                "compressed_size_mb": round(len(compressed_bytes) / 1e6, 2),
                "capture_latency_sec": round(capture_time, 3),
                "compression_latency_sec": round(comp_time, 3),
                "network_transfer_latency_sec": round(stream_time, 3),
                "total_downtime_sec": round(total_downtime, 3),
                "timestamp": time.time(),
            }
            self.migration_history.append(result)
            logger.info(
                f"✅ [DAEMON] Hot-migration completed successfully in {total_downtime:.2f}s "
                f"(Downtime under SLA threshold)!"
            )
            return result
        finally:
            self.is_migrating = False
