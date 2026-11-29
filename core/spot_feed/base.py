"""AetherCompute: Base Spot Connector Interface.

All cloud provider adapters implement this interface to provide normalized
spot market telemetry and preemption warning hooks.
"""

from __future__ import annotations

import abc
import asyncio
from typing import AsyncGenerator, List, Optional
from loguru import logger

from core.spot_feed.models import CloudProvider, SpotPriceTick


class BaseSpotConnector(abc.ABC):
    """Abstract Base Class for Multi-Cloud Spot Connectors."""

    def __init__(self, provider: CloudProvider, api_key: Optional[str] = None):
        self.provider = provider
        self.api_key = api_key
        self._is_running = False

    @abc.abstractmethod
    async def fetch_current_prices(self) -> List[SpotPriceTick]:
        """Fetch current snapshot of spot prices and availability across supported regions."""
        pass

    @abc.abstractmethod
    async def check_eviction_warning(self, instance_id: str) -> bool:
        """Check if a specific running instance has received a termination/preemption signal."""
        pass

    async def stream_ticks(self, interval_sec: float = 2.0) -> AsyncGenerator[List[SpotPriceTick], None]:
        """Continuously stream spot market updates."""
        self._is_running = True
        logger.info(f"[{self.provider.value.upper()}] Starting telemetry stream (interval: {interval_sec}s)")
        try:
            while self._is_running:
                try:
                    ticks = await self.fetch_current_prices()
                    yield ticks
                except Exception as e:
                    logger.error(f"[{self.provider.value.upper()}] Error fetching telemetry: {e}")
                await asyncio.sleep(interval_sec)
        finally:
            self._is_running = False

    def stop_stream(self) -> None:
        self._is_running = False
