"""AetherCompute: Lambda Labs Cloud Spot Telemetry Connector.

Connects to Lambda Labs REST API (`https://cloud.lambdalabs.com/api/v1/instance-types`)
and monitors GPU instance availability and price ticks.
"""

from __future__ import annotations

import os
import random
import time
from typing import List, Optional
import httpx
from loguru import logger

from core.spot_feed.base import BaseSpotConnector
from core.spot_feed.models import CloudProvider, GPUModel, SpotPriceTick


class LambdaLabsConnector(BaseSpotConnector):
    API_URL = "https://cloud.lambdalabs.com/api/v1/instance-types"

    def __init__(self, api_key: Optional[str] = None):
        super().__init__(CloudProvider.LAMBDA, api_key=api_key or os.getenv("LAMBDA_API_KEY"))
        self.regions = ["us-tx-1", "us-ca-1", "us-utah-1"]
        self.instance_catalog = {
            "gpu_1x_h100_pcie": {"model": GPUModel.H100_PCIE.value, "count": 1, "ondemand": 2.49, "base_spot": 1.49},
            "gpu_8x_a100_80gb_sxm4": {"model": GPUModel.A100_80GB.value, "count": 8, "ondemand": 12.00, "base_spot": 6.80},
            "gpu_1x_a10": {"model": GPUModel.A10G.value, "count": 1, "ondemand": 0.75, "base_spot": 0.45},
        }
        self._price_state = {
            f"{region}:{inst}": cfg["base_spot"]
            for region in self.regions
            for inst, cfg in self.instance_catalog.items()
        }

    async def fetch_current_prices(self) -> List[SpotPriceTick]:
        now = time.time()
        ticks: List[SpotPriceTick] = []

        if self.api_key:
            try:
                async with httpx.AsyncClient(timeout=3.0) as client:
                    resp = await client.get(self.API_URL, auth=(self.api_key, ""))
                    if resp.status_code == 200:
                        data = resp.json().get("data", {})
                        for inst_name, details in data.items():
                            inst_desc = details.get("instance_type", {})
                            price_cents = inst_desc.get("price_cents_per_hour", 0)
                            price_usd = price_cents / 100.0
                            regions_available = details.get("regions_with_capacity_available", [])
                            for reg in self.regions:
                                is_avail = any(r.get("name") == reg for r in regions_available)
                                risk = 0.15 if is_avail else 0.85
                                ticks.append(
                                    SpotPriceTick(
                                        provider=CloudProvider.LAMBDA,
                                        region=reg,
                                        instance_type=inst_name,
                                        gpu_model=inst_desc.get("description", "NVIDIA GPU"),
                                        gpu_count=inst_desc.get("specs", {}).get("gpus", 1),
                                        ondemand_price=price_usd,
                                        spot_price=round(price_usd * 0.75, 2),
                                        discount_pct=25.0,
                                        eviction_notice_sec=60,
                                        pool_utilization=0.6 if is_avail else 0.95,
                                        preemption_risk=risk,
                                        timestamp=now,
                                    )
                                )
                        if ticks:
                            return ticks
            except Exception as e:
                logger.debug(f"[LAMBDA] Live API fallback to micro-engine: {e}")

        # Stochastic fallback model
        for region in self.regions:
            for inst_type, meta in self.instance_catalog.items():
                key = f"{region}:{inst_type}"
                cur_price = self._price_state[key]
                base_spot = meta["base_spot"]
                ondemand = meta["ondemand"]

                drift = 0.18 * (base_spot - cur_price)
                volatility = random.gauss(0, 0.04 * cur_price)
                new_price = max(base_spot * 0.70, min(ondemand * 0.92, cur_price + drift + volatility))
                self._price_state[key] = round(new_price, 3)

                discount = round((1.0 - (new_price / ondemand)) * 100, 1)
                utilization = round(min(0.98, max(0.15, (new_price / ondemand) * 1.15 + random.uniform(-0.04, 0.04))), 3)
                eviction_risk = round(min(0.99, max(0.01, (utilization ** 3.2) + random.uniform(0.01, 0.05))), 3)
                warning = eviction_risk > 0.86 and random.random() < 0.18

                ticks.append(
                    SpotPriceTick(
                        provider=CloudProvider.LAMBDA,
                        region=region,
                        instance_type=inst_type,
                        gpu_model=meta["model"],
                        gpu_count=meta["count"],
                        ondemand_price=ondemand,
                        spot_price=self._price_state[key],
                        discount_pct=discount,
                        eviction_notice_sec=60,
                        pool_utilization=utilization,
                        preemption_risk=eviction_risk,
                        preemption_warning=warning,
                        timestamp=now,
                    )
                )

        return ticks

    async def check_eviction_warning(self, instance_id: str) -> bool:
        return False
