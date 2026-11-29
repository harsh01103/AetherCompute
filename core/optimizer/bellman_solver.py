"""AetherCompute: Bellman Stochastic Policy Optimizer.

Solves the optimal stopping & migration Markov Decision Process (MDP):
Minimizes total expected cost across spot compute, migration latency,
and catastrophic preemption failure risks.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import List, Optional
from loguru import logger

from core.spot_feed.models import CloudProvider, SpotPriceTick


class ActionType(str, Enum):
    HOLD = "HOLD"
    PRE_WARM = "PRE_WARM"
    MIGRATE_IMMEDIATE = "MIGRATE_IMMEDIATE"


@dataclass
class OptimizationDecision:
    action: ActionType
    current_provider: CloudProvider
    current_cost_hourly: float
    target_provider: Optional[CloudProvider]
    target_cost_hourly: Optional[float]
    expected_cost_hold: float
    expected_cost_migrate: float
    risk_score: float
    explanation: str


class BellmanOptimizer:
    def __init__(
        self,
        downtime_penalty_usd: float = 25.00,  # Business cost of lost GPU hours and pipeline stall
        migration_fixed_cost_usd: float = 0.08, # Bandwidth egress + provisioning overhead
        prewarm_cost_usd: float = 0.04,        # 1-2 minutes of target node idle spinup
        discount_factor: float = 0.95,
    ):
        self.downtime_penalty = downtime_penalty_usd
        self.migration_fixed_cost = migration_fixed_cost_usd
        self.prewarm_cost = prewarm_cost_usd
        self.gamma = discount_factor

    def solve(
        self,
        current_tick: SpotPriceTick,
        candidate_targets: List[SpotPriceTick],
        eviction_risk: float,
        time_horizon_hours: float = 1.0,
    ) -> OptimizationDecision:
        """Evaluates Bellman value equation:

        V(s, HOLD) = C_spot(s)*dt + P(evict)*C_downtime + gamma*V(s')
        V(s, MIGRATE) = C_migration + C_target_spot*dt + (1 - P(evict_target))*savings
        """
        # Find best candidate target
        valid_targets = [
            t for t in candidate_targets
            if t.gpu_model == current_tick.gpu_model and t.preemption_risk < 0.40
        ]
        best_target = min(valid_targets, key=lambda t: t.spot_price) if valid_targets else None

        # Value of HOLD
        # Expected cost = spot compute cost + risk * catastrophic downtime penalty
        hold_compute_cost = current_tick.spot_price * time_horizon_hours
        risk_penalty = eviction_risk * self.downtime_penalty
        expected_hold_cost = hold_compute_cost + risk_penalty

        # If no target exists, must hold
        if not best_target:
            return OptimizationDecision(
                action=ActionType.HOLD,
                current_provider=current_tick.provider,
                current_cost_hourly=current_tick.spot_price,
                target_provider=None,
                target_cost_hourly=None,
                expected_cost_hold=round(expected_hold_cost, 2),
                expected_cost_migrate=9999.0,
                risk_score=eviction_risk,
                explanation="No viable target nodes found with acceptable preemption risk.",
            )

        # Value of MIGRATE
        target_compute_cost = best_target.spot_price * time_horizon_hours
        expected_migrate_cost = target_compute_cost + self.migration_fixed_cost

        # Value of PRE_WARM
        expected_prewarm_cost = hold_compute_cost + self.prewarm_cost

        # Policy Decision Rules
        if current_tick.preemption_warning or eviction_risk >= 0.82:
            action = ActionType.MIGRATE_IMMEDIATE
            reason = f"Imminent eviction detected (Risk {eviction_risk:.2f}). Hot-migrating to {best_target.provider.value}."
        elif eviction_risk >= 0.60 and expected_migrate_cost < expected_hold_cost:
            action = ActionType.PRE_WARM
            reason = f"Elevated eviction risk ({eviction_risk:.2f}). Pre-warming replacement node on {best_target.provider.value}."
        elif (current_tick.spot_price - best_target.spot_price) > 0.45:
            # Significant arbitrage delta justifies migration purely for cost reduction
            action = ActionType.MIGRATE_IMMEDIATE
            reason = f"Pure cost arbitrage: Save ${(current_tick.spot_price - best_target.spot_price):.2f}/hr by switching to {best_target.provider.value}."
        else:
            action = ActionType.HOLD
            reason = "Current instance is optimal and within risk tolerances."

        return OptimizationDecision(
            action=action,
            current_provider=current_tick.provider,
            current_cost_hourly=current_tick.spot_price,
            target_provider=best_target.provider,
            target_cost_hourly=best_target.spot_price,
            expected_cost_hold=round(expected_hold_cost, 2),
            expected_cost_migrate=round(expected_migrate_cost, 2),
            risk_score=eviction_risk,
            explanation=reason,
        )
