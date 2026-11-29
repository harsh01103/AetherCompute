"""AetherCompute: Data Science Survival Analysis for Spot Instance Eviction.

Implements Weibull and Cox Proportional Hazard modeling to forecast instantaneous
preemption probability lambda(t) and compute optimal dynamic checkpoint intervals.

Mathematical Foundation:
Daly's Theorem extended with real-time hazard rates:
    Delta_t*(t) = sqrt( (2 * tau_ckpt) / lambda(t) )
where:
    tau_ckpt = time cost to write a checkpoint (seconds)
    lambda(t) = instantaneous preemption hazard rate (events per second)
    Delta_t* = mathematically optimal checkpoint interval (seconds) that minimizes total training waste.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional
import numpy as np
from loguru import logger


class SpotHazardSurvivalModel:
    """Parametric Weibull Survival Model for Cloud Spot Instance Preemption."""

    def __init__(
        self,
        weibull_shape_k: float = 1.45,   # k > 1 implies aging/increasing hazard as instance runs longer
        base_scale_lambda_hrs: float = 6.0, # Characteristic lifespan under spot conditions
    ):
        self.k = weibull_shape_k
        self.scale_hrs = base_scale_lambda_hrs

    def compute_instantaneous_hazard(
        self,
        instance_uptime_hours: float,
        pool_utilization: float,
        price_velocity_hourly: float,
        provider_warning_active: bool = False,
    ) -> float:
        """Calculates instantaneous hazard rate lambda(t) in events per hour.

        Weibull Hazard: h(t) = (k / lambda) * (t / lambda)^(k - 1)
        Combined with dynamic covariates (pool utilization, price velocity).
        """
        if provider_warning_active:
            # Imminent termination: hazard rate spikes asymptotically
            return 120.0  # Events per hour equivalent (guaranteed eviction within minutes)

        t = max(0.05, instance_uptime_hours)
        base_hazard = (self.k / self.scale_hrs) * math.pow(t / self.scale_hrs, self.k - 1)

        # Cox proportional covariates:
        # beta_1: pool utilization (exponential stress)
        # beta_2: price acceleration (surge demand)
        util_factor = math.exp(2.5 * (pool_utilization - 0.5))
        velocity_factor = math.exp(1.8 * max(0.0, price_velocity_hourly))

        adjusted_hazard = base_hazard * util_factor * velocity_factor
        return float(np.clip(adjusted_hazard, 0.01, 100.0))

    def compute_eviction_probability_window(
        self,
        uptime_hours: float,
        window_minutes: float,
        pool_utilization: float,
        price_velocity: float,
    ) -> float:
        """Probability of eviction within the next `window_minutes`."""
        hazard_per_hour = self.compute_instantaneous_hazard(uptime_hours, pool_utilization, price_velocity)
        hazard_per_min = hazard_per_hour / 60.0
        # Cumulative probability from exponential survival S(t) = exp(-integral h(u)du)
        prob = 1.0 - math.exp(-hazard_per_min * window_minutes)
        return float(np.clip(prob, 0.001, 0.999))


class AdaptiveCheckpointScheduler:
    """Computes the mathematically optimal checkpoint interval using Daly's Theorem.

    Balancing checkpoint write overhead against expected wasted work upon eviction:
        Delta_t* = sqrt( 2 * tau_ckpt / lambda(t) )
    """

    def __init__(
        self,
        checkpoint_latency_sec: float = 0.5, # Fast Zstd async checkpoint latency
        min_interval_sec: float = 15.0,      # Floor to prevent excessive NVMe thrashing
        max_interval_sec: float = 300.0,     # Ceiling during calm, low-hazard periods
    ):
        self.tau_ckpt = checkpoint_latency_sec
        self.min_interval_sec = min_interval_sec
        self.max_interval_sec = max_interval_sec
        self.model = SpotHazardSurvivalModel()

    def get_optimal_checkpoint_interval(
        self,
        instance_uptime_sec: float,
        pool_utilization: float,
        price_velocity_hourly: float = 0.0,
        provider_warning_active: bool = False,
    ) -> Dict[str, Any]:
        """Calculates optimal checkpoint frequency for the current cluster state."""
        uptime_hrs = instance_uptime_sec / 3600.0
        hazard_per_hr = self.model.compute_instantaneous_hazard(
            instance_uptime_hours=uptime_hrs,
            pool_utilization=pool_utilization,
            price_velocity_hourly=price_velocity_hourly,
            provider_warning_active=provider_warning_active,
        )

        # Convert hazard to events per second: lambda_sec = hazard_per_hr / 3600
        lambda_sec = max(1e-6, hazard_per_hr / 3600.0)

        # Daly's Formula: Delta_t* = sqrt( 2 * tau / lambda )
        optimal_sec = math.sqrt((2.0 * self.tau_ckpt) / lambda_sec)

        # If cloud preemption warning is already active, force emergency interval
        if provider_warning_active:
            effective_interval = 0.0  # Immediate flush
        else:
            effective_interval = float(np.clip(optimal_sec, self.min_interval_sec, self.max_interval_sec))

        risk_next_10m = self.model.compute_eviction_probability_window(
            uptime_hrs, 10.0, pool_utilization, price_velocity_hourly
        )

        return {
            "optimal_checkpoint_interval_sec": round(effective_interval, 1),
            "hazard_rate_per_hour": round(hazard_per_hr, 3),
            "preemption_risk_next_10min_pct": round(risk_next_10m * 100, 1),
            "theoretical_overhead_pct": round((self.tau_ckpt / max(1.0, effective_interval)) * 100, 2),
            "mode": "EMERGENCY_FLUSH" if provider_warning_active else ("HIGH_RISK_ADAPTIVE" if effective_interval < 45 else "STABLE_ADAPTIVE"),
        }
