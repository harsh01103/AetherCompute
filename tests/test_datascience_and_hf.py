"""Unit tests for Data Science Survival Modeling and HuggingFace Integration."""

from starlette.testclient import TestClient
from api.server import app
from core.datascience.survival_model import AdaptiveCheckpointScheduler, SpotHazardSurvivalModel
from core.runtime.integrations.huggingface_callback import AetherHuggingFaceCallback

client = TestClient(app)


def test_weibull_hazard_and_daly_scheduler():
    model = SpotHazardSurvivalModel(weibull_shape_k=1.45, base_scale_lambda_hrs=6.0)

    # 1. Base hazard calculation
    h1 = model.compute_instantaneous_hazard(instance_uptime_hours=1.0, pool_utilization=0.5, price_velocity_hourly=0.0)
    assert h1 > 0.0

    # 2. As pool utilization spikes to 95%, hazard must increase
    h_spike = model.compute_instantaneous_hazard(instance_uptime_hours=1.0, pool_utilization=0.95, price_velocity_hourly=0.1)
    assert h_spike > h1

    # 3. Daly's Scheduler
    scheduler = AdaptiveCheckpointScheduler(min_interval_sec=15.0, max_interval_sec=300.0)
    res = scheduler.get_optimal_checkpoint_interval(
        instance_uptime_sec=7200,
        pool_utilization=0.6,
        price_velocity_hourly=0.02,
    )
    assert 15.0 <= res["optimal_checkpoint_interval_sec"] <= 300.0
    assert "hazard_rate_per_hour" in res
    assert "preemption_risk_next_10min_pct" in res

    # 4. Emergency mode when cloud warning is active
    res_emergency = scheduler.get_optimal_checkpoint_interval(
        instance_uptime_sec=7200,
        pool_utilization=0.9,
        provider_warning_active=True,
    )
    assert res_emergency["mode"] == "EMERGENCY_FLUSH"


def test_api_dashboard_and_certificate_endpoints():
    # Test Dashboard HTML endpoint
    resp_dash = client.get("/dashboard")
    assert resp_dash.status_code == 200
    assert "AetherCompute" in resp_dash.text
    assert "text/html" in resp_dash.headers["content-type"]

    # Test CFO Certificate endpoint
    resp_cert = client.get("/api/v1/finops/certificate")
    assert resp_cert.status_code == 200
    cert_data = resp_cert.json()
    assert "certificate_id" in cert_data
    assert "sha256_signature" in cert_data
    assert cert_data["status"] == "VERIFIED_AUDITABLE"

    # Test Data Science Hazard endpoint
    resp_hazard = client.get("/api/v1/datascience/hazard")
    assert resp_hazard.status_code == 200
    h_data = resp_hazard.json()
    assert "optimal_checkpoint_interval_sec" in h_data
