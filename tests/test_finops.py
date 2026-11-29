"""Unit tests for FinOps savings metering and value-share ledger."""

from core.finops.metering import FinOpsLedger, JobSpendRecord


def test_finops_gainshare_calculation():
    ledger = FinOpsLedger(value_share_pct=0.15)

    # 8x H100 run for 50 hours
    # On-demand: $3.85 * 8 = $30.80/hr -> $1,540 total
    # RunPod Spot: $1.99 * 8 = $15.92/hr -> $796 total
    # Gross savings: $744
    record = JobSpendRecord(
        job_id="job-llama-finetune",
        gpu_type="NVIDIA-H100-80GB",
        gpu_count=8,
        provider="runpod",
        region="us-central",
        ondemand_hourly_rate=3.85,
        spot_hourly_rate=1.99,
        hours_billed=50.0,
    )
    ledger.record_job_spend(record)

    statement = ledger.generate_statement()

    assert statement["total_ondemand_baseline_usd"] == 1540.0
    assert statement["total_spot_spend_usd"] == 796.0
    assert statement["gross_dollars_saved_usd"] == 744.0
    # 15% of $744 = $111.60
    assert statement["aether_15pct_fee_usd"] == 111.60
    # Net saved = $632.40
    assert statement["net_customer_savings_usd"] == 632.40
    assert statement["customer_roi_multiple"] > 5.0
