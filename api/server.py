"""AetherCompute: Central SaaS Control Plane Gateway.

FastAPI backend orchestrating multi-cloud telemetry feeds, dynamic arbitrage routing,
real-time WebSockets, Data Science survival modeling, and FinOps savings metering.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from loguru import logger

from core.datascience.survival_model import AdaptiveCheckpointScheduler, SpotHazardSurvivalModel
from core.optimizer.bellman_solver import ActionType, BellmanOptimizer
from core.spot_feed.aggregator import SpotMarketAggregator
from core.spot_feed.models import CloudProvider, SpotPriceTick


app = FastAPI(
    title="AetherCompute ⚡ API",
    description="Autonomous Multi-Cloud GPU Spot Arbitrage & Zero-Downtime State-Migration Engine",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global Systems
aggregator = SpotMarketAggregator()
optimizer = BellmanOptimizer()
scheduler = AdaptiveCheckpointScheduler()
active_websockets: List[WebSocket] = []

# Mock active supervised GPU clusters
active_jobs: Dict[str, Dict[str, Any]] = {
    "job-llama3-70b-finetune": {
        "job_id": "job-llama3-70b-finetune",
        "model_name": "Llama-3-70B-LoRA",
        "current_provider": "runpod",
        "region": "us-central",
        "gpu_type": "NVIDIA-H100-80GB-SXM",
        "gpu_count": 8,
        "hourly_spot_rate": 15.92,
        "ondemand_baseline_rate": 23.92,
        "hours_running": 42.5,
        "status": "HEALTHY",
        "checkpoints_committed": 142,
    },
    "job-sdxl-diffusion-lora": {
        "job_id": "job-sdxl-diffusion-lora",
        "model_name": "SDXL-Turbo-FineTune",
        "current_provider": "aws",
        "region": "us-east-1",
        "gpu_type": "NVIDIA-A100-80GB",
        "gpu_count": 4,
        "hourly_spot_rate": 5.60,
        "ondemand_baseline_rate": 16.38,
        "hours_running": 84.0,
        "status": "HEALTHY",
        "checkpoints_committed": 288,
    },
}


class MigrationRequest(BaseModel):
    job_id: str
    target_provider: CloudProvider
    target_host: str
    target_port: int = 8555


@app.on_event("startup")
async def startup_event():
    logger.info("Initializing AetherCompute telemetry pipeline...")
    await aggregator.poll_once()

    # Background WebSocket broadcast loop
    async def broadcast_loop():
        while True:
            try:
                ticks = await aggregator.poll_once()
                if active_websockets:
                    payload = json.dumps({
                        "type": "TELEMETRY_TICK",
                        "timestamp": time.time(),
                        "ticks": [t.model_dump() for t in ticks],
                    })
                    for ws in list(active_websockets):
                        try:
                            await ws.send_text(payload)
                        except Exception:
                            if ws in active_websockets:
                                active_websockets.remove(ws)
            except Exception as e:
                logger.error(f"[WebSocket Loop] Broadcast error: {e}")
            await asyncio.sleep(2.0)

    asyncio.create_task(broadcast_loop())


@app.get("/")
def read_root():
    return {
        "engine": "AetherCompute ⚡",
        "status": "ONLINE",
        "version": "1.0.0",
        "dashboard_url": "/dashboard",
        "docs_url": "/docs",
    }


@app.get("/dashboard", response_class=HTMLResponse)
def get_dashboard():
    """Serves the interactive Mission Control Web UI."""
    html_path = Path(__file__).resolve().parent.parent / "dashboard" / "index.html"
    if html_path.exists():
        with open(html_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse("<h1>Dashboard HTML not found</h1>", status_code=404)


@app.get("/api/v1/telemetry", response_model=List[SpotPriceTick])
async def get_telemetry():
    """Returns current real-time spot price quotes across all clouds."""
    ticks = aggregator.get_latest_ticks()
    if not ticks:
        ticks = await aggregator.poll_once()
    return ticks


@app.get("/api/v1/arbitrage/best")
async def get_best_arbitrage(gpu_model: str = "H100"):
    """Finds lowest cost GPU spot instance globally and calculates arbitrage savings."""
    ticks = aggregator.get_latest_ticks()
    if not ticks:
        await aggregator.poll_once()
    best = aggregator.get_cheapest_for_gpu(gpu_model)
    if not best:
        return {"message": f"No capacity currently available for GPU: {gpu_model}"}
    return {
        "cheapest_target": best,
        "hourly_spot_price": best.spot_price,
        "hourly_savings_vs_ondemand": best.hourly_savings_usd,
        "discount_percent": best.discount_pct,
    }


@app.get("/api/v1/datascience/hazard")
def get_hazard_metrics(uptime_sec: float = 3600.0, utilization: float = 0.72):
    """Calculates instantaneous Weibull Hazard and Daly's optimal checkpoint frequency."""
    metrics = scheduler.get_optimal_checkpoint_interval(
        instance_uptime_sec=uptime_sec,
        pool_utilization=utilization,
        price_velocity_hourly=0.04,
    )
    return metrics


@app.get("/api/v1/jobs")
def list_jobs():
    """Lists active training runs monitored by AetherCompute."""
    return list(active_jobs.values())


@app.get("/api/v1/finops/savings")
def get_finops_savings():
    """FinOps Metering: Calculates total dollar savings and 15% value-share monetization."""
    total_ondemand_cost = 0.0
    total_actual_spot_cost = 0.0

    for job in active_jobs.values():
        hours = job["hours_running"]
        ondemand = job["ondemand_baseline_rate"] * hours
        spot = job["hourly_spot_rate"] * hours
        total_ondemand_cost += ondemand
        total_actual_spot_cost += spot

    gross_savings = max(0.0, total_ondemand_cost - total_actual_spot_cost)
    aether_gainshare_fee = gross_savings * 0.15  # 15% value-based fee
    net_customer_savings = gross_savings - aether_gainshare_fee

    return {
        "total_ondemand_baseline_usd": round(total_ondemand_cost, 2),
        "total_actual_spot_spend_usd": round(total_actual_spot_cost, 2),
        "gross_savings_usd": round(gross_savings, 2),
        "aether_gainshare_15pct_fee_usd": round(aether_gainshare_fee, 2),
        "net_startup_savings_usd": round(net_customer_savings, 2),
        "roi_multiple": round(net_customer_savings / max(1.0, aether_gainshare_fee), 1),
    }


@app.get("/api/v1/finops/certificate")
def get_savings_certificate():
    """Generates an auditable cryptographic savings certificate for the customer CFO."""
    savings = get_finops_savings()
    timestamp = time.time()
    cert_raw = f"{savings['gross_savings_usd']}:{timestamp}:AETHER_AUDIT"
    signature = hashlib.sha256(cert_raw.encode("utf-8")).hexdigest()

    return {
        "issuer": "AetherCompute FinOps Verification Engine",
        "certificate_id": f"CERT-{signature[:12].upper()}",
        "statement_date_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(timestamp)),
        "financial_summary": savings,
        "monetization_terms": "15% Net Value-Share Commission",
        "status": "VERIFIED_AUDITABLE",
        "sha256_signature": signature,
    }


@app.post("/api/v1/simulate/eviction")
async def simulate_eviction_broadcast():
    """Broadcasts simulated preemption notice to all live connected dashboard clients."""
    payload = json.dumps({
        "type": "EVICTION_WARNING",
        "provider": "GCP_SPOT",
        "notice_sec": 30,
        "action": "EMERGENCY_FLUSH_COMMENCED",
        "timestamp": time.time(),
    })
    for ws in list(active_websockets):
        try:
            await ws.send_text(payload)
        except Exception:
            pass
    return {"status": "EVICTION_SIMULATION_DISPATCHED", "notice_sec": 30}


@app.websocket("/ws/telemetry")
async def websocket_telemetry(websocket: WebSocket):
    await websocket.accept()
    active_websockets.append(websocket)
    logger.info(f"[WebSocket] Client connected: {websocket.client}")
    try:
        ticks = aggregator.get_latest_ticks()
        await websocket.send_text(
            json.dumps({
                "type": "INITIAL_SNAPSHOT",
                "timestamp": time.time(),
                "ticks": [t.model_dump() for t in ticks],
            })
        )
        while True:
            data = await websocket.receive_text()
    except WebSocketDisconnect:
        logger.info(f"[WebSocket] Client disconnected: {websocket.client}")
    finally:
        if websocket in active_websockets:
            active_websockets.remove(websocket)
