"""
ui.py — Real-time terminal dashboard using the rich library.

Displays live metrics from Orian Serve:
  - L1 / L2 cache hit rates
  - Tokens saved (estimated API cost avoided)
  - Requests throttled
  - CPU% and RAM%
  - Drift status
  - Requests per second
"""

import time
import threading
from rich.live import Live
from rich.table import Table
from rich.panel import Panel
from rich.columns import Columns
from rich.text import Text
from rich.console import Console
from orian_serve.dashboard.metrics_store import MetricsStore, MetricSnapshot


class Dashboard:
    """
    Rich-based terminal dashboard for Orian Serve.

    Usage:
        store = MetricsStore()
        dashboard = Dashboard(store)
        dashboard.start()   # begins rendering in terminal
        # ...
        dashboard.stop()
    """

    def __init__(
        self,
        store: MetricsStore,
        refresh_rate: float = 1.0,
    ) -> None:
        self._store = store
        self._refresh_rate = refresh_rate
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._console = Console()

    def start(self) -> None:
        """Start the dashboard rendering thread."""
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            daemon=True,
            name="orian-dashboard",
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop the dashboard."""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=3.0)

    def _run(self) -> None:
        with Live(
            self._render(),
            console=self._console,
            refresh_per_second=int(1 / self._refresh_rate),
            screen=False,
        ) as live:
            while not self._stop_event.is_set():
                live.update(self._render())
                time.sleep(self._refresh_rate)

    def _render(self) -> Panel:
        snap = self._store.latest()
        if snap is None:
            snap = MetricSnapshot(timestamp=time.time())

        # ── Cache panel ─────────────────────────────────────────────────────
        cache_table = Table(show_header=True, header_style="bold cyan", box=None)
        cache_table.add_column("Layer", style="dim")
        cache_table.add_column("Hit Rate", justify="right")
        cache_table.add_column("Tokens Saved", justify="right")
        cache_table.add_row(
            "L1 Exact",
            _pct(snap.l1_hit_rate),
            "",
        )
        cache_table.add_row(
            "L2 Semantic",
            _pct(snap.l2_hit_rate),
            f"{snap.tokens_saved:,}",
        )

        # ── System panel ────────────────────────────────────────────────────
        sys_table = Table(show_header=False, box=None)
        sys_table.add_column("Metric", style="dim")
        sys_table.add_column("Value", justify="right")
        sys_table.add_row("CPU", _bar(snap.cpu_pct))
        sys_table.add_row("RAM", _bar(snap.ram_pct))
        sys_table.add_row("Req/s", f"{snap.requests_per_second:.1f}")
        sys_table.add_row("Throttled", str(snap.requests_throttled))

        # ── Drift status ────────────────────────────────────────────────────
        drift_color = {"ok": "green", "warning": "yellow", "critical": "red"}.get(
            snap.drift_status, "white"
        )
        drift_icon = {"ok": "✓", "warning": "⚠", "critical": "✗"}.get(
            snap.drift_status, "?"
        )
        drift_text = Text(
            f"{drift_icon} {snap.drift_status.upper()}",
            style=f"bold {drift_color}",
        )

        # ── Assemble layout ─────────────────────────────────────────────────
        ts = time.strftime("%H:%M:%S", time.localtime(snap.timestamp))

        content = Columns(
            [
                Panel(cache_table, title="[bold]Cache[/bold]", border_style="blue"),
                Panel(sys_table, title="[bold]System[/bold]", border_style="cyan"),
                Panel(drift_text, title="[bold]Drift[/bold]", border_style=drift_color),
            ],
            equal=True,
        )

        return Panel(
            content,
            title=f"[bold green]ORIAN Serve[/bold green]  [dim]{ts}[/dim]",
            border_style="green",
        )


def _pct(val: float) -> str:
    color = "green" if val > 0.5 else ("yellow" if val > 0.2 else "red")
    return f"[{color}]{val:.1%}[/{color}]"


def _bar(pct: float) -> str:
    color = "green" if pct < 60 else ("yellow" if pct < 80 else "red")
    filled = int(pct / 10)
    bar = "█" * filled + "░" * (10 - filled)
    return f"[{color}]{bar}[/{color}] {pct:.0f}%"
