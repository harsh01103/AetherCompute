"""AetherCompute: FinOps Savings Metering & Value-Share Ledger.

Provides auditable billing calculations comparing customer-attested on-demand
cloud baselines against realized spot instance execution costs.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List
from pydantic import BaseModel, Field


class JobSpendRecord(BaseModel):
    job_id: str
    gpu_type: str
    gpu_count: int
    provider: str
    region: str
    ondemand_hourly_rate: float
    spot_hourly_rate: float
    hours_billed: float
    interruptions_count: int = 0
    created_at: float = Field(default_factory=time.time)

    @property
    def ondemand_baseline_total(self) -> float:
        return self.ondemand_hourly_rate * self.gpu_count * self.hours_billed

    @property
    def spot_spend_total(self) -> float:
        return self.spot_hourly_rate * self.gpu_count * self.hours_billed

    @property
    def gross_savings(self) -> float:
        return max(0.0, self.ondemand_baseline_total - self.spot_spend_total)


class FinOpsLedger:
    """Manages customer usage metering and calculates 15% value-share fees."""

    def __init__(self, value_share_pct: float = 0.15):
        self.value_share_pct = value_share_pct
        self.records: List[JobSpendRecord] = []

    def record_job_spend(self, record: JobSpendRecord) -> None:
        self.records.append(record)

    def generate_statement(self) -> Dict[str, Any]:
        """Generates summary statement for customer invoicing."""
        total_ondemand = sum(r.ondemand_baseline_total for r in self.records)
        total_spot = sum(r.spot_spend_total for r in self.records)
        gross_savings = sum(r.gross_savings for r in self.records)
        aether_fee = gross_savings * self.value_share_pct
        net_saved = gross_savings - aether_fee

        effective_discount = (gross_savings / max(0.01, total_ondemand)) * 100
        roi_multiplier = net_saved / max(0.01, aether_fee)

        return {
            "total_jobs_tracked": len(self.records),
            "total_ondemand_baseline_usd": round(total_ondemand, 2),
            "total_spot_spend_usd": round(total_spot, 2),
            "gross_dollars_saved_usd": round(gross_savings, 2),
            "effective_discount_pct": round(effective_discount, 1),
            "aether_15pct_fee_usd": round(aether_fee, 2),
            "net_customer_savings_usd": round(net_saved, 2),
            "customer_roi_multiple": round(roi_multiplier, 1),
            "timestamp": time.time(),
        }
