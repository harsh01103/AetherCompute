"""AetherCompute: Normalized Spot Telemetry Data Models.

Provides unified schemas for multi-cloud GPU spot market data across AWS, RunPod,
Lambda Labs, Vast.ai, and other providers.
"""

from __future__ import annotations

import time
from enum import Enum
from typing import Any, Dict, Optional
from pydantic import BaseModel, Field


class CloudProvider(str, Enum):
    AWS = "aws"
    RUNPOD = "runpod"
    LAMBDA = "lambda_labs"
    VAST_AI = "vast_ai"
    GCP = "gcp"


class GPUModel(str, Enum):
    H100_SXM = "NVIDIA-H100-80GB-SXM"
    H100_PCIE = "NVIDIA-H100-80GB-PCIe"
    A100_80GB = "NVIDIA-A100-80GB"
    A100_40GB = "NVIDIA-A100-40GB"
    L40S = "NVIDIA-L40S-48GB"
    A10G = "NVIDIA-A10G-24GB"
    RTX4090 = "NVIDIA-RTX-4090-24GB"


class SpotPriceTick(BaseModel):
    """Normalized real-time quote for a GPU instance across any cloud."""
    provider: CloudProvider
    region: str
    instance_type: str
    gpu_model: str
    gpu_count: int = 1
    ondemand_price: float = Field(..., description="On-demand price per hour in USD")
    spot_price: float = Field(..., description="Current spot price per hour in USD")
    discount_pct: float = Field(..., description="Percentage discount relative to on-demand")
    eviction_notice_sec: int = Field(default=30, description="Eviction notice time provided by cloud in seconds")
    pool_utilization: float = Field(default=0.5, description="Estimated regional capacity utilization [0.0 - 1.0]")
    preemption_risk: float = Field(default=0.1, description="Predicted probability of preemption [0.0 - 1.0]")
    preemption_warning: bool = Field(default=False, description="True if provider has issued an explicit termination signal")
    timestamp: float = Field(default_factory=time.time)

    @property
    def hourly_savings_usd(self) -> float:
        return max(0.0, self.ondemand_price - self.spot_price)

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class ArbitrageOpportunity(BaseModel):
    """Calculated arbitrage spread between current running node and best spot target."""
    current_node_id: str
    current_provider: CloudProvider
    current_price: float
    target_provider: CloudProvider
    target_region: str
    target_gpu: str
    target_price: float
    hourly_net_delta: float
    eviction_risk_cur: float
    recommended_action: str = Field(..., description="MIGRATE, HOLD, or PRE_WARM")
    estimated_migration_cost_usd: float = 0.05
    timestamp: float = Field(default_factory=time.time)
