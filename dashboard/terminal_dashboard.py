"""Live terminal dashboard - Part E bonus (+10 points)."""
import time
import httpx
from rich.console import Console
from rich.live import Live
from rich.table import Table
from rich.panel import Panel
from rich.layout import Layout

API_BASE = "http://localhost:8000"
STORE_ID = "STORE_BLR_002"
REFRESH_INTERVAL = 2


def fetch_metrics():
    try:
        r = httpx.get(f"{API_BASE}/stores/{STORE_ID}/metrics", timeout=3.0)
        return r.json()
    except Exception:
        return None


def fetch_anomalies():
    try:
        r = httpx.get(f"{API_BASE}/stores/{STORE_ID}/anomalies", timeout=3.0)
        return r.json()
    except Exception:
        return None


def build_dashboard(metrics, anomalies):
    layout = Layout()
    header = Panel(
        f"[bold cyan]Store Intelligence Live Dashboard[/bold cyan] | Store: {STORE_ID}",
        style="bold white on dark_blue",
    )

    if metrics:
        metrics_table = Table(title="Real-Time Metrics", show_header=True, header_style="bold magenta")
        metrics_table.add_column("Metric", style="cyan")
        metrics_table.add_column("Value", style="green")
        metrics_table.add_row("Unique Visitors", str(metrics.get("unique_visitors", 0)))
        metrics_table.add_row("Conversion Rate", f"{metrics.get('conversion_rate', 0) * 100:.2f}%")
        metrics_table.add_row("Queue Depth", str(metrics.get("queue_depth", 0)))
        metrics_table.add_row("Abandonment Rate", f"{metrics.get('abandonment_rate', 0) * 100:.2f}%")
        metrics_table.add_row("Total Transactions", str(metrics.get("total_transactions", 0)))
        metrics_table.add_row("Total Sales (INR)", f"₹{metrics.get('total_sales_inr', 0):,.2f}")
        dwell = metrics.get("avg_dwell_ms", {})
        if dwell:
            metrics_table.add_row("--- Zone Dwell ---", "---")
            for zone, ms in dwell.items():
                metrics_table.add_row(f"  {zone}", f"{ms:.0f} ms")
        metrics_panel = Panel(metrics_table, title="[bold green]Metrics[/bold green]", border_style="green")
    else:
        metrics_panel = Panel("[red]API unreachable[/red]", title="Metrics", border_style="red")

    if anomalies and anomalies.get("anomalies"):
        anomaly_table = Table(title="Active Anomalies", show_header=True, header_style="bold red")
        anomaly_table.add_column("Type", style="yellow")
        anomaly_table.add_column("Severity", style="red")
        anomaly_table.add_column("Message", style="white")
        for a in anomalies["anomalies"]:
            anomaly_table.add_row(a.get("anomaly_type", "N/A"), a.get("severity", "INFO"), a.get("message", "")[:50])
        anomaly_panel = Panel(anomaly_table, title="[bold red]Anomalies[/bold red]", border_style="red")
    else:
        anomaly_panel = Panel("[green]No active anomalies[/green]", title="Anomalies", border_style="green")

    try:
        health = httpx.get(f"{API_BASE}/health", timeout=2.0).json()
        status = f"[green]● HEALTHY[/green] | Uptime: {health.get('uptime_seconds', 0):.0f}s"
    except Exception:
        status = "[red]● OFFLINE[/red]"
    footer = Panel(status, style="bold white on black")

    layout.split_column(Layout(header, size=3), Layout(name="main"), Layout(footer, size=3))
    layout["main"].split_row(Layout(metrics_panel, ratio=2), Layout(anomaly_panel, ratio=1))
    return layout


def run_dashboard():
    console = Console()
    console.print("[bold yellow]Starting Live Dashboard...[/bold yellow]")
    console.print(f"Polling API every {REFRESH_INTERVAL}s. Press Ctrl+C to exit.\n")
    with Live(refresh_per_second=1, screen=True) as live:
        while True:
            metrics = fetch_metrics()
            anomalies = fetch_anomalies()
            live.update(build_dashboard(metrics, anomalies))
            time.sleep(REFRESH_INTERVAL)


if __name__ == "__main__":
    run_dashboard()
