"""AetherCompute: Multi-Cloud Spot Market Aggregator.

Ingests and unifies real-time feeds across all registered cloud connectors,
computes regional price spreads, and yields market liquidity metrics.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict, deque
import time
from typing import Callable, Deque, Dict, List, Optional
from loguru import logger

from core.spot_feed.base import BaseSpotConnector
from core.spot_feed.connectors.aws_connector import AWSSpotConnector
from core.spot_feed.connectors.lambda_connector import LambdaLabsConnector
from core.spot_feed.connectors.runpod_connector import RunPodSpotConnector
from core.spot_feed.models import ArbitrageOpportunity, CloudProvider, SpotPriceTick


class SpotMarketAggregator:
    def __init__(self, history_len: int = 100):
        self.connectors: Dict[CloudProvider, BaseSpotConnector] = {
            CloudProvider.AWS: AWSSpotConnector(),
            CloudProvider.RUNPOD: RunPodSpotConnector(),
            CloudProvider.LAMBDA: LambdaLabsConnector(),
        }
        self.history_len = history_len
        # Key: "provider:region:gpu_model" -> deque of SpotPriceTick
        self._history: Dict[str, Deque[SpotPriceTick]] = defaultdict(lambda: deque(maxlen=history_len))
        self._latest_ticks: Dict[str, SpotPriceTick] = {}
        self._subscribers: List[Callable[[List[SpotPriceTick]], None]] = []
        self._running = False
        self._task: Optional[asyncio.Task] = None

    def register_connector(self, provider: CloudProvider, connector: BaseSpotConnector) -> None:
        self.connectors[provider] = connector

    def subscribe(self, callback: Callable[[List[SpotPriceTick]], None]) -> None:
        self._subscribers.append(callback)

    def unsubscribe(self, callback: Callable[[List[SpotPriceTick]], None]) -> None:
        if callback in self._subscribers:
            self._subscribers.remove(callback)

    async def poll_once(self) -> List[SpotPriceTick]:
        """Poll all providers concurrently and update cache."""
        tasks = [conn.fetch_current_prices() for conn in self.connectors.values()]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        all_ticks: List[SpotPriceTick] = []
        for res in results:
            if isinstance(res, list):
                all_ticks.extend(res)
            elif isinstance(res, Exception):
                logger.error(f"[Aggregator] Connector error during poll: {res}")

        now = time.time()
        for tick in all_ticks:
            key = f"{tick.provider.value}:{tick.region}:{tick.gpu_model}"
            self._history[key].append(tick)
            self._latest_ticks[key] = tick

        for sub in self._subscribers:
            try:
                sub(all_ticks)
            except Exception as e:
                logger.error(f"[Aggregator] Error in subscriber callback: {e}")

        return all_ticks

    async def start_polling(self, interval_sec: float = 2.0) -> None:
        self._running = True
        logger.info(f"[Aggregator] Starting multi-cloud aggregator with {len(self.connectors)} connectors...")
        while self._running:
            await self.poll_once()
            await asyncio.sleep(interval_sec)

    def stop_polling(self) -> None:
        self._running = False
        if self._task and not self._task.done():
            self._task.cancel()

    def get_latest_ticks(self) -> List[SpotPriceTick]:
        return list(self._latest_ticks.values())

    def get_cheapest_for_gpu(self, gpu_model: str) -> Optional[SpotPriceTick]:
        """Find the cheapest spot instance globally for a specific GPU model."""
        matching = [
            t for t in self._latest_ticks.values()
            if gpu_model.lower() in t.gpu_model.lower()
        ]
        if not matching:
            return None
        return min(matching, key=lambda t: t.spot_price / max(1, t.gpu_count))

    def evaluate_arbitrage(
        self,
        current_node_id: str,
        current_provider: CloudProvider,
        current_price: float,
        gpu_model: str,
        current_eviction_risk: float,
    ) -> Optional[ArbitrageOpportunity]:
        """Evaluates whether to HOLD, PRE_WARM, or MIGRATE to an alternate cloud spot node."""
        target = self.get_cheapest_for_gpu(gpu_model)
        if not target:
            return None

        hourly_delta = current_price - target.spot_price
        migration_cost = 0.05  # Estimated cost of bandwidth & target spinup time

        # Decision thresholds
        if current_eviction_risk >= 0.80 or target.preemption_warning:
            action = "MIGRATE"
        elif current_eviction_risk >= 0.65 or hourly_delta > 0.40:
            action = "PRE_WARM"
        elif hourly_delta > 0.70:
            # Huge price disparity: migrate for pure cost savings
            action = "MIGRATE"
        else:
            action = "HOLD"

        return ArbitrageOpportunity(
            current_node_id=current_node_id,
            current_provider=current_provider,
            current_price=current_price,
            target_provider=target.provider,
            target_region=target.region,
            target_gpu=target.gpu_model,
            target_price=target.spot_price,
            hourly_net_delta=round(hourly_delta, 3),
            eviction_risk_cur=current_eviction_risk,
            recommended_action=action,
            estimated_migration_cost_usd=migration_cost,
        )
