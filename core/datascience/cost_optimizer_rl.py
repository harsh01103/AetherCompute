"""AetherCompute: Multi-Cloud Global Spot Arbitrage Portfolio Optimizer.

Solves the real-time cross-cloud arbitrage optimization problem across
AWS, RunPod, Lambda Labs, and GCP, recommending the optimal compute provider
based on price spreads, egress costs, and preemption hazard rates.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
from loguru import logger

from core.spot_feed.models import CloudProvider, SpotPriceTick


class MultiCloudRouteRecommendation(BaseModel):
    current_provider: str
    current_hourly_cost: float
    optimal_provider: str
    optimal_region: str
    optimal_hourly_cost: float
    hourly_savings_usd: float
    estimated_job_savings_usd: float
    migration_cost_usd: float
    net_roi_percent: float
    confidence_score: float
    action: str = Field(..., description="MIGRATE, PRE_WARM, or HOLD")
    rationale: str
    timestamp: float = Field(default_factory=time.time)


class GlobalSpotArbitrageEngine:
    """Optimizes GPU compute placement across global cloud providers."""

    def __init__(self, migration_fixed_cost_usd: float = 0.12):
        self.migration_fixed_cost = migration_fixed_cost_usd

    def evaluate_global_market(
        self,
        current_tick: SpotPriceTick,
        all_candidate_ticks: List[SpotPriceTick],
        job_remaining_hours: float = 12.0,
    ) -> MultiCloudRouteRecommendation:
        """Finds the global optimal cloud target for the active GPU workload."""
        # Filter for identical GPU architecture with lower preemption risk
        target_candidates = [
            t for t in all_candidate_ticks
            if t.gpu_model == current_tick.gpu_model and t.preemption_risk < 0.45
        ]

        if not target_candidates:
            return MultiCloudRouteRecommendation(
                current_provider=current_tick.provider.value,
                current_hourly_cost=current_tick.spot_price,
                optimal_provider=current_tick.provider.value,
                optimal_region=current_tick.region,
                optimal_hourly_cost=current_tick.spot_price,
                hourly_savings_usd=0.0,
                estimated_job_savings_usd=0.0,
                migration_cost_usd=0.0,
                net_roi_percent=0.0,
                confidence_score=0.95,
                action="HOLD",
                rationale="Current provider is optimal. No alternative clouds meet risk thresholds.",
            )

        # Sort by spot price
        best_candidate = min(target_candidates, key=lambda t: t.spot_price)
        hourly_delta = current_tick.spot_price - best_candidate.spot_price
        gross_job_savings = hourly_delta * job_remaining_hours
        net_savings = gross_job_savings - self.migration_fixed_cost

        # Decision rules
        is_eviction_imminent = current_tick.preemption_warning or current_tick.preemption_risk > 0.80
        is_substantial_savings = hourly_delta > 0.35 and net_savings > 5.0

        if is_eviction_imminent:
            action = "MIGRATE"
            rationale = (
                f"Emergency preemption risk on {current_tick.provider.value} ({current_tick.preemption_risk*100:.1f}%). "
                f"Hot-routing to {best_candidate.provider.value} ({best_candidate.region}) at ${best_candidate.spot_price:.2f}/hr."
            )
            confidence = 0.99
        elif is_substantial_savings:
            action = "MIGRATE"
            roi = (net_savings / max(0.01, self.migration_fixed_cost)) * 100
            rationale = (
                f"Significant multi-cloud price spread: Switching from {current_tick.provider.value} to "
                f"{best_candidate.provider.value} saves ${hourly_delta:.2f}/hr (${net_savings:.2f} over run)."
            )
            confidence = 0.92
        elif current_tick.preemption_risk > 0.60:
            action = "PRE_WARM"
            rationale = f"Elevated hazard on {current_tick.provider.value}. Pre-warming reserve node on {best_candidate.provider.value}."
            confidence = 0.85
        else:
            action = "HOLD"
            rationale = "Current node is cost-optimal and within safety parameters."
            confidence = 0.90

        roi_pct = round((net_savings / max(0.01, self.migration_fixed_cost)) * 100, 1) if net_savings > 0 else 0.0

        return MultiCloudRouteRecommendation(
            current_provider=current_tick.provider.value,
            current_hourly_cost=current_tick.spot_price,
            optimal_provider=best_candidate.provider.value,
            optimal_region=best_candidate.region,
            optimal_hourly_cost=best_candidate.spot_price,
            hourly_savings_usd=round(max(0.0, hourly_delta), 3),
            estimated_job_savings_usd=round(max(0.0, net_savings), 2),
            migration_cost_usd=self.migration_fixed_cost,
            net_roi_percent=roi_pct,
            confidence_score=confidence,
            action=action,
            rationale=rationale,
        )
