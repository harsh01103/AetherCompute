"""AetherCompute: Native HuggingFace Transformers Trainer Integration.

Provides a 1-line callback for any HuggingFace LLM/Diffusion training pipeline:
    trainer = Trainer(..., callbacks=[AetherHuggingFaceCallback(job_id="llama3-lora")])
"""

from __future__ import annotations

import os
from typing import Any, Optional
from loguru import logger

from core.runtime.aether_wrapper import AetherSpotCheckpoint


class AetherHuggingFaceCallback:
    """Drop-in HuggingFace TrainerCallback for Spot Instance Zero-Downtime Resilience."""

    def __init__(
        self,
        job_id: str,
        checkpoint_dir: str = "./checkpoints",
        checkpoint_interval_steps: int = 25,
        max_ring_snapshots: int = 3,
    ):
        self.job_id = job_id
        self.aether = AetherSpotCheckpoint(
            job_id=job_id,
            checkpoint_dir=checkpoint_dir,
            checkpoint_interval_steps=checkpoint_interval_steps,
            max_ring_snapshots=max_ring_snapshots,
            enable_watcher=True,
        )

    def on_train_begin(self, args: Any, state: Any, control: Any, model: Any = None, **kwargs):
        """Checks for previous interrupted state and reloads weights and step cursor."""
        if model is not None:
            epoch, next_step, extra = self.aether.resume_if_available(model=model)
            if next_step > 0:
                logger.info(f"🔄 [AetherHF] Resumed HuggingFace training at global step {next_step}")
                state.global_step = next_step
                state.epoch = epoch

    def on_step_end(self, args: Any, state: Any, control: Any, model: Any = None, optimizer: Any = None, **kwargs):
        """Evaluates non-blocking checkpoint and monitors for 30s cloud eviction notices."""
        step = getattr(state, "global_step", 0)
        epoch = int(getattr(state, "epoch", 1) or 1)

        should_stop = self.aether.step(
            epoch=epoch,
            step=step,
            model=model,
            optimizer=optimizer,
            extra_state={"hf_loss": getattr(state, "log_history", [{}])[-1].get("loss") if getattr(state, "log_history", None) else None},
        )

        if should_stop:
            logger.warning("🚨 [AetherHF] Cloud spot preemption detected! Instructing HuggingFace Trainer to halt cleanly.")
            control.should_training_stop = True
            control.should_save = False

    def on_train_end(self, args: Any, state: Any, control: Any, **kwargs):
        self.aether.close()
