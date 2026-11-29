"""AetherCompute: Multi-Cloud GPU Spot Market Telemetry Simulator.

Simulates real-world micro-market dynamics of GPU spot instances:
- Geometric Brownian motion with mean-reverting price drift.
- Dynamic regional availability and compute pool depletion.
- Stochastic preemption warnings (e.g. AWS 2-minute notice, RunPod 30s notice).
"""

import asyncio
import json
import random
import time
from dataclasses import dataclass, asdict
from typing import Dict, List
from loguru import logger

@dataclass
class SpotTick:
    timestamp: float
    provider: str
    region: str
    gpu_type: str
    ondemand_price: float
    spot_price: float
    discount_pct: float
    pool_utilization: float
    preemption_risk: float
    preemption_warning: bool

class CloudSpotSimulator:
    def __init__(self):
        self.providers = {
            "AWS": {"regions": ["us-east-1", "eu-west-1"], "base_on": 3.85, "base_spot": 1.15, "vol": 0.04},
            "RunPod": {"regions": ["us-central", "eu-ro"], "base_on": 2.20, "base_spot": 0.74, "vol": 0.07},
            "LambdaLabs": {"regions": ["us-tx-1", "us-ca-1"], "base_on": 2.49, "base_spot": 0.99, "vol": 0.05},
            "VastAI": {"regions": ["decentralized-1"], "base_on": 1.95, "base_spot": 0.58, "vol": 0.11},
        }
        self.current_spot: Dict[str, float] = {}
        for prov, cfg in self.providers.items():
            for reg in cfg["regions"]:
                self.current_spot[f"{prov}:{reg}"] = cfg["base_spot"]

    def generate_tick(self) -> List[SpotTick]:
        ticks = []
        now = time.time()
        for prov, cfg in self.providers.items():
            for reg in cfg["regions"]:
                key = f"{prov}:{reg}"
                cur = self.current_spot[key]
                base_on = cfg["base_on"]
                
                # Mean-reverting price shock (Ornstein-Uhlenbeck style)
                mean_rev = 0.15 * (cfg["base_spot"] - cur)
                shock = random.gauss(0, cfg["vol"] * cur)
                new_price = max(0.30, min(base_on * 0.95, cur + mean_rev + shock))
                self.current_spot[key] = round(new_price, 3)
                
                # Pool utilization & preemption risk
                discount = round((1.0 - (new_price / base_on)) * 100, 1)
                util = min(1.0, max(0.2, (new_price / base_on) + random.uniform(-0.1, 0.1)))
                
                # Non-linear eviction risk when utilization spikes > 85%
                risk = round(min(0.99, (util ** 3) + random.uniform(0.01, 0.05)), 3)
                warning = risk > 0.85 and random.random() < 0.25

                tick = SpotTick(
                    timestamp=now,
                    provider=prov,
                    region=reg,
                    gpu_type="NVIDIA-H100-80GB",
                    ondemand_price=base_on,
                    spot_price=new_price,
                    discount_pct=discount,
                    pool_utilization=round(util * 100, 1),
                    preemption_risk=risk,
                    preemption_warning=warning
                )
                ticks.append(tick)
        return ticks

async def run_telemetry_loop(interval_sec: float = 2.0):
    sim = CloudSpotSimulator()
    logger.info("Starting AetherCompute Live Spot Telemetry Feed...")
    while True:
        ticks = sim.generate_tick()
        # Find best arbitrage opportunity
        cheapest = min(ticks, key=lambda t: t.spot_price)
        high_risk = [t for t in ticks if t.preemption_warning or t.preemption_risk > 0.80]
        
        logger.info(
            f"TICK: Best Arbitrage -> {cheapest.provider}:{cheapest.region} at ${cheapest.spot_price}/hr ({cheapest.discount_pct}% off). "
            f"High-Risk Nodes: {len(high_risk)}"
        )
        if high_risk:
            for hr in high_risk:
                logger.warning(f"⚠️ EVICTION THREAT DETECTED: {hr.provider}:{hr.region} (Risk: {hr.preemption_risk:.2f}) -> Triggering Bellman Migration Gate!")
        
        await asyncio.sleep(interval_sec)

if __name__ == "__main__":
    asyncio.run(run_telemetry_loop())
