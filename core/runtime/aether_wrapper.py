"""AetherCompute: Drop-in Asynchronous PyTorch & ML Training Checkpointer.

Provides non-blocking background checkpointing to local NVMe, bounded-loss recovery,
and instant spot termination handling.
"""

from __future__ import annotations

import concurrent.futures
import copy
import os
import random
import time
from typing import Any, Callable, Dict, Optional, Tuple
from loguru import logger
import numpy as np

from core.runtime.ring_buffer import CheckpointMeta, NVMERingBuffer
from core.runtime.termination_watcher import TerminationWatcher


class AetherSpotCheckpoint:
    """Drop-in resilience wrapper for PyTorch and deep learning training loops."""

    def __init__(
        self,
        job_id: str,
        checkpoint_dir: str = "./checkpoints",
        checkpoint_interval_steps: int = 50,
        checkpoint_interval_sec: Optional[float] = 60.0,
        max_ring_snapshots: int = 3,
        compression_level: int = 3,
        enable_watcher: bool = True,
    ):
        self.job_id = job_id
        self.interval_steps = checkpoint_interval_steps
        self.interval_sec = checkpoint_interval_sec
        self.ring_buffer = NVMERingBuffer(
            checkpoint_dir=checkpoint_dir,
            max_snapshots=max_ring_snapshots,
            compression_level=compression_level,
        )
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="AetherCkptWorker")
        self.active_future: Optional[concurrent.futures.Future] = None
        self.last_checkpoint_time = time.time()
        self.last_checkpoint_step = -1
        self.eviction_detected = False
        self.termination_watcher: Optional[TerminationWatcher] = None

        if enable_watcher:
            self.termination_watcher = TerminationWatcher(
                on_eviction_callback=self._handle_eviction_signal
            )
            self.termination_watcher.start()

    def _handle_eviction_signal(self, provider: str, notice_sec: int) -> None:
        logger.warning(
            f"🚨 [AetherWrapper] Spot eviction notice received from {provider} "
            f"({notice_sec}s remaining). Flagging graceful shutdown at next batch boundary."
        )
        self.eviction_detected = True

    def _clone_state(self, obj: Any) -> Any:
        """Recursively clones model or optimizer states and safely moves CUDA tensors to CPU host memory."""
        if hasattr(obj, "state_dict") and callable(obj.state_dict):
            return self._clone_state(obj.state_dict())
        elif hasattr(obj, "detach") and hasattr(obj, "cpu"):
            return obj.detach().cpu().clone()
        elif isinstance(obj, dict):
            return {k: self._clone_state(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._clone_state(v) for v in obj]
        elif isinstance(obj, tuple):
            return tuple(self._clone_state(v) for v in obj)
        elif isinstance(obj, np.ndarray):
            return obj.copy()
        else:
            try:
                return copy.deepcopy(obj)
            except Exception:
                return obj

    def _capture_rng_states(self) -> Dict[str, Any]:
        """Captures global Python, NumPy, and PyTorch RNG states for deterministic restart."""
        rng_state = {
            "python_random": random.getstate(),
            "numpy_random": np.random.get_state(),
        }
        try:
            import torch
            rng_state["torch_cpu"] = torch.get_rng_state()
            if torch.cuda.is_available():
                rng_state["torch_cuda"] = torch.cuda.get_rng_state_all()
        except ImportError:
            pass
        return rng_state

    def _restore_rng_states(self, rng_state: Dict[str, Any]) -> None:
        """Restores RNG states for deterministic resumption."""
        if "python_random" in rng_state:
            random.setstate(rng_state["python_random"])
        if "numpy_random" in rng_state:
            np.random.set_state(rng_state["numpy_random"])
        try:
            import torch
            if "torch_cpu" in rng_state:
                torch.set_rng_state(rng_state["torch_cpu"])
            if "torch_cuda" in rng_state and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(rng_state["torch_cuda"])
        except ImportError:
            pass

    def step(
        self,
        epoch: int,
        step: int,
        model: Any,
        optimizer: Any = None,
        extra_state: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Non-blocking step checkpoint hook called at the end of each training batch.

        Returns:
            should_stop (bool): True if spot eviction is imminent and the process
                                should cleanly terminate immediately.
        """
        now = time.time()
        time_elapsed = now - self.last_checkpoint_time
        steps_elapsed = step - self.last_checkpoint_step

        # Check if scheduled checkpoint is due
        is_step_due = (self.interval_steps > 0) and (steps_elapsed >= self.interval_steps)
        is_time_due = (self.interval_sec is not None) and (time_elapsed >= self.interval_sec)
        is_emergency = self.eviction_detected

        if is_step_due or is_time_due or is_emergency:
            # 1. Wait for any previous background checkpoint to finish (usually already done)
            if self.active_future and not self.active_future.done():
                self.active_future.result(timeout=5.0)

            # 2. Extract snapshot state in memory (fast memory clone, < 50ms)
            state_dict = {
                "epoch": epoch,
                "step": step,
                "model_state": self._clone_state(model),
                "optimizer_state": self._clone_state(optimizer) if optimizer is not None else None,
                "rng_state": self._capture_rng_states(),
                "extra": extra_state or {},
                "saved_at": now,
            }

            # 3. Offload Zstandard compression + NVMe write to background worker
            if is_emergency:
                # Emergency preemption: synchronously commit atomic flush
                logger.warning("🚨 [AetherWrapper] Executing emergency atomic flush before termination...")
                self.ring_buffer.save_checkpoint_atomic(self.job_id, epoch, step, state_dict)
            else:
                # Normal iteration: asynchronous offload (training loop continues immediately!)
                self.active_future = self.executor.submit(
                    self.ring_buffer.save_checkpoint_atomic,
                    self.job_id,
                    epoch,
                    step,
                    state_dict,
                )

            self.last_checkpoint_time = now
            self.last_checkpoint_step = step

        # If eviction notice received, signal loop to break cleanly
        if self.eviction_detected:
            logger.info(f"🛑 [AetherWrapper] Clean break at Epoch {epoch}, Step {step}. Bounded loss: 0 steps.")
            return True

        return False

    def resume_if_available(
        self,
        model: Any,
        optimizer: Any = None,
    ) -> Tuple[int, int, Dict[str, Any]]:
        """Restores model, optimizer, and RNG states if a valid snapshot exists.

        Returns:
            (start_epoch, start_step, extra_state)
        """
        res = self.ring_buffer.load_latest_checkpoint(self.job_id)
        if not res:
            logger.info("[AetherWrapper] No previous checkpoint found. Starting fresh training run.")
            return 0, 0, {}

        state_dict, meta = res
        epoch = state_dict.get("epoch", 0)
        step = state_dict.get("step", 0)

        # Restore model
        model_state = state_dict.get("model_state")
        if model_state is not None:
            if hasattr(model, "load_state_dict") and callable(model.load_state_dict):
                model.load_state_dict(model_state)
            elif isinstance(model, dict):
                model.update(model_state)

        # Restore optimizer
        opt_state = state_dict.get("optimizer_state")
        if opt_state is not None and optimizer is not None:
            if hasattr(optimizer, "load_state_dict") and callable(optimizer.load_state_dict):
                optimizer.load_state_dict(opt_state)
            elif isinstance(optimizer, dict):
                optimizer.update(opt_state)

        # Restore RNG
        if "rng_state" in state_dict:
            self._restore_rng_states(state_dict["rng_state"])

        extra = state_dict.get("extra", {})
        logger.info(
            f"🔄 [AetherWrapper] Resumed job {self.job_id} from Step {step} (Epoch {epoch}) "
            f"via atomic checkpoint {meta.checksum[:6]}."
        )
        return epoch, step + 1, extra

    def close(self) -> None:
        if self.termination_watcher:
            self.termination_watcher.stop()
        if self.active_future and not self.active_future.done():
            self.active_future.result(timeout=10.0)
        self.executor.shutdown(wait=True)
