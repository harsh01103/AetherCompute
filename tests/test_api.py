"""Unit tests for AetherCompute Control Plane FastAPI Gateway."""

import pytest
from starlette.testclient import TestClient
from api.server import app

client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ONLINE"
    assert "AetherCompute" in data["engine"]


def test_telemetry_endpoint():
    response = client.get("/api/v1/telemetry")
    assert response.status_code == 200
    ticks = response.json()
    assert isinstance(ticks, list)
    assert len(ticks) > 0


def test_arbitrage_best_endpoint():
    response = client.get("/api/v1/arbitrage/best?gpu_model=H100")
    assert response.status_code == 200
    data = response.json()
    assert "hourly_spot_price" in data or "message" in data


def test_jobs_endpoint():
    response = client.get("/api/v1/jobs")
    assert response.status_code == 200
    jobs = response.json()
    assert len(jobs) >= 2


def test_finops_savings_endpoint():
    response = client.get("/api/v1/finops/savings")
    assert response.status_code == 200
    data = response.json()
    assert "gross_savings_usd" in data
    assert "aether_gainshare_15pct_fee_usd" in data
    assert "net_startup_savings_usd" in data
    assert data["gross_savings_usd"] > 0
