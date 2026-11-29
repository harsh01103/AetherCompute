"""Unit tests for Delta Checkpointing, Idle Drain Watchdog, and Global Spot Arbitrage."""

import time
import numpy as np
import pytest

from core.datascience.cost_optimizer_rl import GlobalSpotArbitrageEngine
from core.runtime.delta_checkpointer import DeltaCheckpointer
from core.runtime.idle_detector import GPUIdleDrainDetector
from core.spot_feed.models import CloudProvider, SpotPriceTick


def test_delta_checkpointer_saves_bandwidth_and_reconstructs():
    checkpointer = DeltaCheckpointer(compression_level=3)

    # 5 layer model
    state_step_1 = {
        f"layer_{i}": np.random.randn(200, 200).astype(np.float32)
        for i in range(5)
    }

    # Step 1: Base full snapshot
    comp_base, payload_base = checkpointer.create_delta_snapshot("job-1", 1, 1, state_step_1)
    assert payload_base.total_parameters_count == 5
    assert len(payload_base.frozen_tensor_keys) == 0

    # Step 2: Mutate ONLY layer_0 (simulating active LoRA adapter / top layer update)
    state_step_2 = {k: v.copy() for k, v in state_step_1.items()}
    state_step_2["layer_0"] += 0.5

    comp_delta, payload_delta = checkpointer.create_delta_snapshot("job-1", 1, 2, state_step_2)

    # Must identify that 4 layers are frozen and only 1 mutated
    assert len(payload_delta.frozen_tensor_keys) == 4
    assert len(payload_delta.mutated_tensors) == 1
    assert "layer_0" in payload_delta.mutated_tensors
    assert payload_delta.bandwidth_saved_pct >= 50.0  # Huge savings!

    # Reconstruction test
    reconstructed = checkpointer.reconstruct_full_state(comp_delta)
    assert len(reconstructed) == 5
    np.testing.assert_allclose(reconstructed["layer_0"], state_step_2["layer_0"])
    np.testing.assert_allclose(reconstructed["layer_1"], state_step_1["layer_1"])


def test_idle_drain_detector():
    triggered = []

    def on_idle():
        triggered.append(True)

    detector = GPUIdleDrainDetector(idle_timeout_sec=0.25, on_idle_timeout_hook=on_idle)
    detector.start()
    time.sleep(0.4)
    detector.stop()

    assert detector.idle_triggered is True
    assert len(triggered) == 1


def test_global_spot_arbitrage_engine():
    engine = GlobalSpotArbitrageEngine(migration_fixed_cost_usd=0.10)

    # AWS node with high risk and high price
    current_tick = SpotPriceTick(
        provider=CloudProvider.AWS,
        region="us-east-1",
        instance_type="p5.48xlarge",
        gpu_model="NVIDIA-H100-80GB-SXM",
        gpu_count=8,
        ondemand_price=98.32,
        spot_price=32.50,
        discount_pct=66.9,
        preemption_risk=0.88,
        preemption_warning=True,
    )

    # Candidate nodes
    candidates = [
        SpotPriceTick(
            provider=CloudProvider.RUNPOD,
            region="us-central",
            instance_type="8x-h100-sxm",
            gpu_model="NVIDIA-H100-80GB-SXM",
            gpu_count=8,
            ondemand_price=23.92,
            spot_price=15.92,
            discount_pct=33.4,
            preemption_risk=0.20,
            preemption_warning=False,
        )
    ]

    rec = engine.evaluate_global_market(current_tick, candidates, job_remaining_hours=10.0)

    assert rec.action == "MIGRATE"
    assert rec.optimal_provider == "runpod"
    assert rec.hourly_savings_usd > 15.0
    assert rec.estimated_job_savings_usd > 100.0
