"""Unit tests for AetherCompute Spot Ingestion & Aggregator."""

import pytest
from core.spot_feed.models import CloudProvider, SpotPriceTick
from core.spot_feed.connectors.aws_connector import AWSSpotConnector
from core.spot_feed.connectors.runpod_connector import RunPodSpotConnector
from core.spot_feed.connectors.lambda_connector import LambdaLabsConnector
from core.spot_feed.aggregator import SpotMarketAggregator


@pytest.mark.asyncio
async def test_aws_connector_generates_valid_ticks():
    connector = AWSSpotConnector()
    ticks = await connector.fetch_current_prices()
    assert len(ticks) > 0
    for tick in ticks:
        assert tick.provider == CloudProvider.AWS
        assert tick.spot_price > 0
        assert tick.ondemand_price >= tick.spot_price
        assert 0.0 <= tick.preemption_risk <= 1.0


@pytest.mark.asyncio
async def test_runpod_connector_generates_valid_ticks():
    connector = RunPodSpotConnector()
    ticks = await connector.fetch_current_prices()
    assert len(ticks) > 0
    for tick in ticks:
        assert tick.provider == CloudProvider.RUNPOD
        assert tick.eviction_notice_sec == 30
        assert tick.discount_pct > 0


@pytest.mark.asyncio
async def test_lambda_connector_generates_valid_ticks():
    connector = LambdaLabsConnector()
    ticks = await connector.fetch_current_prices()
    assert len(ticks) > 0
    for tick in ticks:
        assert tick.provider == CloudProvider.LAMBDA
        assert tick.eviction_notice_sec == 60


@pytest.mark.asyncio
async def test_aggregator_polls_and_finds_arbitrage():
    aggregator = SpotMarketAggregator()
    ticks = await aggregator.poll_once()
    assert len(ticks) >= 3

    # Check finding cheapest H100
    cheapest = aggregator.get_cheapest_for_gpu("H100")
    assert cheapest is not None
    assert "h100" in cheapest.gpu_model.lower()

    # Evaluate arbitrage
    opp = aggregator.evaluate_arbitrage(
        current_node_id="node-aws-01",
        current_provider=CloudProvider.AWS,
        current_price=3.50,
        gpu_model="H100",
        current_eviction_risk=0.88,
    )
    assert opp is not None
    assert opp.recommended_action == "MIGRATE"
