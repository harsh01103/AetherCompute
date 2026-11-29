"""Unit tests for Bellman Stochastic Policy Optimizer."""

from core.optimizer.bellman_solver import ActionType, BellmanOptimizer
from core.spot_feed.models import CloudProvider, SpotPriceTick


def test_bellman_hold_when_safe():
    optimizer = BellmanOptimizer()

    current_tick = SpotPriceTick(
        provider=CloudProvider.AWS,
        region="us-east-1",
        instance_type="p5.48xlarge",
        gpu_model="NVIDIA-H100-80GB-SXM",
        gpu_count=8,
        ondemand_price=98.32,
        spot_price=30.00,
        discount_pct=69.0,
        preemption_risk=0.10,
        preemption_warning=False,
    )

    candidates = [
        SpotPriceTick(
            provider=CloudProvider.RUNPOD,
            region="us-central",
            instance_type="8x-h100",
            gpu_model="NVIDIA-H100-80GB-SXM",
            gpu_count=8,
            ondemand_price=23.92,
            spot_price=29.90,  # Negligible price difference
            discount_pct=0.0,
            preemption_risk=0.15,
            preemption_warning=False,
        )
    ]

    dec = optimizer.solve(current_tick, candidates, eviction_risk=0.10)
    assert dec.action == ActionType.HOLD


def test_bellman_migrate_on_eviction_warning():
    optimizer = BellmanOptimizer()

    current_tick = SpotPriceTick(
        provider=CloudProvider.AWS,
        region="us-east-1",
        instance_type="p5.48xlarge",
        gpu_model="NVIDIA-H100-80GB-SXM",
        gpu_count=8,
        ondemand_price=98.32,
        spot_price=32.00,
        discount_pct=67.0,
        preemption_risk=0.95,
        preemption_warning=True,  # Imminent cutoff
    )

    candidates = [
        SpotPriceTick(
            provider=CloudProvider.RUNPOD,
            region="us-central",
            instance_type="8x-h100",
            gpu_model="NVIDIA-H100-80GB-SXM",
            gpu_count=8,
            ondemand_price=23.92,
            spot_price=16.00,
            discount_pct=33.0,
            preemption_risk=0.15,
            preemption_warning=False,
        )
    ]

    dec = optimizer.solve(current_tick, candidates, eviction_risk=0.95)
    assert dec.action == ActionType.MIGRATE_IMMEDIATE
    assert dec.target_provider == CloudProvider.RUNPOD


def test_bellman_no_targets_fallback():
    optimizer = BellmanOptimizer()
    current_tick = SpotPriceTick(
        provider=CloudProvider.AWS,
        region="us-east-1",
        instance_type="p5.48xlarge",
        gpu_model="NVIDIA-H100-80GB-SXM",
        gpu_count=8,
        ondemand_price=98.32,
        spot_price=30.00,
        discount_pct=69.0,
        preemption_risk=0.30,
        preemption_warning=False,
    )
    dec = optimizer.solve(current_tick, [], eviction_risk=0.30)
    assert dec.action == ActionType.HOLD
    assert dec.target_provider is None
