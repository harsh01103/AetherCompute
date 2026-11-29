"""AetherCompute: Eviction Risk Predictor.

Estimates the instantaneous probability of instance preemption P(evict | t)
based on price velocity, regional pool depletion, and provider hazard rates.
"""

from __future__ import annotations

import math
from typing import Deque, List, Optional
import numpy as np
from loguru import logger

from core.spot_feed.models import SpotPriceTick


class EvictionRiskPredictor:
    def __init__(self, warning_threshold: float = 0.80, prewarm_threshold: float = 0.65):
        self.warning_threshold = warning_threshold
        self.prewarm_threshold = prewarm_threshold

    def calculate_price_velocity(self, recent_ticks: List[SpotPriceTick]) -> float:
        """Computes price rate of change dP/dt over the last observed window."""
        if len(recent_ticks) < 2:
            return 0.0
        
        t0, p0 = recent_ticks[0].timestamp, recent_ticks[0].spot_price
        t1, p1 = recent_ticks[-1].timestamp, recent_ticks[-1].spot_price
        dt = max(0.001, t1 - t0)
        dp = p1 - p0
        return dp / dt  # USD per second

    def predict_eviction_probability(
        self,
        current_tick: SpotPriceTick,
        history: Optional[List[SpotPriceTick]] = None,
    ) -> float:
        """Computes composite eviction risk in range [0.0, 1.0].

        Combines:
        1. Explicit provider termination notices (weight 1.0)
        2. Capacity pool utilization (exponential curve)
        3. Price acceleration / velocity
        """
        # If cloud provider sent 30s/120s termination signal, eviction is imminent
        if current_tick.preemption_warning:
            return 0.99

        util = current_tick.pool_utilization
        # Non-linear capacity saturation: as pool fills > 80%, eviction risk accelerates
        base_util_risk = math.pow(util, 3.2)

        # Price velocity component
        velocity_penalty = 0.0
        if history and len(history) >= 3:
            vel = self.calculate_price_velocity(history)
            if vel > 0:
                # Upward price pressure indicates surge demand and imminent eviction
                velocity_penalty = min(0.35, vel * 10.0)

        composite_risk = min(0.99, max(0.01, base_util_risk + velocity_penalty))
        return round(composite_risk, 3)

    def evaluate_node_health(self, tick: SpotPriceTick, history: Optional[List[SpotPriceTick]] = None) -> str:
        risk = self.predict_eviction_probability(tick, history)
        if risk >= self.warning_threshold:
            return "CRITICAL_EVICTION_IMMINENT"
        elif risk >= self.prewarm_threshold:
            return "ELEVATED_PREWARM_RECOMMENDED"
        else:
            return "HEALTHY"
