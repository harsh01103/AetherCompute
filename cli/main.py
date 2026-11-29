"""AetherCompute: Enterprise Command-Line Interface.

Empowers AI engineers and DevOps teams to monitor GPU spot arbitrage,
run benchmarks, inspect FinOps savings, and simulate preemption recovery.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

# Ensure root directory is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from api.server import active_jobs, aggregator, scheduler
from core.finops.metering import FinOpsLedger, JobSpendRecord
from core.runtime.benchmarks import run_aether_async_benchmark, run_eviction_and_recovery_demo, run_synchronous_baseline

console = Console()


@click.group()
def cli():
    """AetherCompute ⚡ Enterprise GPU Spot Arbitrage & Resilience CLI."""
    pass


@cli.command("status")
def status_cmd():
    """Displays real-time cluster health, active jobs, and FinOps savings."""
    console.print(Panel.fit("[bold cyan]AetherCompute ⚡ Distributed Fleet Status[/bold cyan]\n[dim]Autonomous Spot Resilience & Checkpoint Engine[/dim]", border_style="cyan"))

    table = Table(title="Protected GPU Clusters", border_style="dim")
    table.add_column("Job ID", style="bold white")
    table.add_column("Model", style="cyan")
    table.add_column("Provider", style="magenta")
    table.add_column("Hardware", style="green")
    table.add_column("Uptime", style="yellow")
    table.add_column("Spot Rate", style="cyan")
    table.add_column("Gross Saved", style="bold green")
    table.add_column("Status", style="bold green")

    for j in active_jobs.values():
        savings = (j["ondemand_baseline_rate"] - j["hourly_spot_rate"]) * j["hours_running"]
        table.add_row(
            j["job_id"],
            j["model_name"],
            f"{j['current_provider'].upper()} ({j['region']})",
            f"{j['gpu_count']}x {j['gpu_type']}",
            f"{j['hours_running']:.1f}h",
            f"${j['hourly_spot_rate']:.2f}/h",
            f"+${savings:.2f}",
            f"[green]● {j['status']}[/green]",
        )

    console.print(table)


@cli.command("arbitrage")
def arbitrage_cmd():
    """Displays global real-time spot price quotes and arbitrage spreads."""
    import asyncio
    ticks = asyncio.run(aggregator.poll_once())

    table = Table(title="Global Multi-Cloud Spot Ticker", border_style="cyan")
    table.add_column("Provider", style="bold magenta")
    table.add_column("Region", style="white")
    table.add_column("Instance / GPU", style="bold white")
    table.add_column("On-Demand", style="red")
    table.add_column("Spot Price", style="bold green")
    table.add_column("Discount", style="bold green")
    table.add_column("Preemption Risk", style="yellow")

    for t in sorted(ticks, key=lambda x: x.spot_price):
        risk_color = "red" if t.preemption_risk > 0.75 else ("yellow" if t.preemption_risk > 0.40 else "green")
        table.add_row(
            t.provider.value.upper(),
            t.region,
            f"{t.instance_type} ({t.gpu_count}x {t.gpu_model})",
            f"${t.ondemand_price:.2f}",
            f"${t.spot_price:.2f}",
            f"{t.discount_pct}%",
            f"[{risk_color}]{t.preemption_risk * 100:.1f}%[/{risk_color}]",
        )

    console.print(table)


@cli.command("finops")
def finops_cmd():
    """Generates auditable FinOps savings report for customer invoicing."""
    ledger = FinOpsLedger(value_share_pct=0.15)
    for j in active_jobs.values():
        ledger.record_job_spend(
            JobSpendRecord(
                job_id=j["job_id"],
                gpu_type=j["gpu_type"],
                gpu_count=j["gpu_count"],
                provider=j["current_provider"],
                region=j["region"],
                ondemand_hourly_rate=j["ondemand_baseline_rate"],
                spot_hourly_rate=j["hourly_spot_rate"],
                hours_billed=j["hours_running"],
            )
        )
    stmt = ledger.generate_statement()

    console.print(Panel.fit(
        f"[bold green]CFO SAVINGS AUDIT STATEMENT[/bold green]\n"
        f"Attested On-Demand Baseline:  [red]${stmt['total_ondemand_baseline_usd']:.2f}[/red]\n"
        f"Realized Spot Spend:          [cyan]${stmt['total_spot_spend_usd']:.2f}[/cyan]\n"
        f"[bold]Gross Dollars Saved:[/bold]        [bold green]${stmt['gross_dollars_saved_usd']:.2f}[/bold green] ({stmt['effective_discount_pct']}% Net Discount)\n"
        f"Aether 15% Value-Share Fee:   [yellow]${stmt['aether_15pct_fee_usd']:.2f}[/yellow]\n"
        f"[bold]Net Customer Cash Retained:[/bold] [bold cyan]${stmt['net_customer_savings_usd']:.2f}[/bold cyan]\n"
        f"Customer ROI Multiplier:      [bold magenta]{stmt['customer_roi_multiple']:.1f}x Guaranteed ROI[/bold magenta]",
        border_style="green",
    ))


@cli.command("benchmark")
def benchmark_cmd():
    """Runs latency benchmarks comparing blocking save vs Aether async ring save."""
    console.print("[yellow]Executing AetherCompute High-Throughput Checkpoint Benchmark...[/yellow]")
    sync_total, sync_avg, sync_max = run_synchronous_baseline(30, 10)
    async_total, async_avg, async_max = run_aether_async_benchmark(30, 10)

    reduction = ((sync_total - async_total) / sync_total) * 100

    table = Table(title="Checkpointing Performance Benchmark", border_style="cyan")
    table.add_column("Engine", style="bold white")
    table.add_column("Total Duration", style="cyan")
    table.add_column("Max Step Latency", style="yellow")
    table.add_column("Overhead Impact", style="bold green")

    table.add_row("Standard Blocking Save", f"{sync_total:.3f}s", f"{sync_max*1000:.1f}ms", "[red]Stalls GPU Execution[/red]")
    table.add_row("Aether Async Zstd Ring", f"{async_total:.3f}s", f"{async_max*1000:.1f}ms", f"[bold green]{reduction:.1f}% Faster (Non-blocking)[/bold green]")

    console.print(table)
    console.print("\n[cyan]Executing Automated Eviction & Recovery Demonstration...[/cyan]")
    run_eviction_and_recovery_demo()


if __name__ == "__main__":
    cli()
