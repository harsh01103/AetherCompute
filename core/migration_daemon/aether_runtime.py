"""AetherCompute: Drop-in Deep Learning Runtime Hook.

Injects zero-latency state serialization triggers into standard PyTorch
or custom deep learning training loops.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, Optional
from loguru import logger


class AetherRuntime:
    """SDK client embedded in the startup's training script."""

    def __init__(
        self,
        job_id: str,
        state_dict_provider: Optional[Callable[[], Dict[str, Any]]] = None,
        state_restore_hook: Optional[Callable[[Dict[str, Any]], None]] = None,
    ):
        self.job_id = job_id
        self.state_dict_provider = state_dict_provider
        self.state_restore_hook = state_restore_hook
        self.migration_requested = False
        self.current_epoch = 0
        self.current_step = 0
        self.total_saved_usd = 0.0

    def capture_state(self) -> Dict[str, Any]:
        """Grabs active weights, optimizer moments, and step counters."""
        if self.state_dict_provider:
            return self.state_dict_provider()
        return {
            "epoch": self.current_epoch,
            "step": self.current_step,
            "timestamp": time.time(),
        }

    def restore_state(self, state_dict: Dict[str, Any]) -> None:
        """Injects migrated weights & optimizer state back into PyTorch runtime."""
        self.current_epoch = state_dict.get("epoch", self.current_epoch)
        self.current_step = state_dict.get("step", self.current_step)
        if self.state_restore_hook:
            self.state_restore_hook(state_dict)
        logger.info(f"[AetherRuntime] State rehydrated at Epoch {self.current_epoch}, Step {self.current_step}")

    def step(self, epoch: int, step: int) -> bool:
        """Called inside the training loop (e.g. at every batch or step).

        Returns True if a migration interruption is requested.
        """
        self.current_epoch = epoch
        self.current_step = step
        return self.migration_requested

    def request_migration(self) -> None:
        self.migration_requested = True
