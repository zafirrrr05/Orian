"""
system_monitor.py — Real-time CPU/RAM monitor that drives adaptive rate limiting.

Polls system metrics every second using psutil. When CPU or RAM exceeds
the high-water threshold, it tightens the rate limiter. When metrics
recover below the low-water threshold, it relaxes limits back to normal.

This is the "adaptive" core that makes ORIAN's rate limiter distinct
from a simple static req/sec throttle.
"""

import threading
import time
import psutil


class SystemMonitor:
    """
    Background system monitor that adaptively adjusts rate limits.

    Thresholds:
      - CPU > high_cpu_pct  → tighten (reduce refill rate by 20%)
      - CPU < low_cpu_pct   → relax (restore original refill rate)
      - RAM > high_ram_pct  → tighten
      - RAM < low_ram_pct   → relax

    Usage:
        monitor = SystemMonitor(lanes)
        monitor.start()
        # ... serving requests ...
        monitor.stop()
    """

    def __init__(
        self,
        lanes: "PriorityLanes",
        poll_interval: float = 1.0,
        high_cpu_pct: float = 80.0,
        low_cpu_pct: float = 60.0,
        high_ram_pct: float = 85.0,
        low_ram_pct: float = 65.0,
        tighten_factor: float = 0.8,
    ) -> None:
        """
        Args:
            lanes:          PriorityLanes instance to control
            poll_interval:  Seconds between polls (default 1.0)
            high_cpu_pct:   CPU% threshold to trigger tightening
            low_cpu_pct:    CPU% threshold to trigger relaxing
            high_ram_pct:   RAM% threshold to trigger tightening
            low_ram_pct:    RAM% threshold to trigger relaxing
            tighten_factor: Rate multiplier when tightening (0 < x < 1)
        """
        self._lanes = lanes
        self.poll_interval = poll_interval
        self.high_cpu_pct = high_cpu_pct
        self.low_cpu_pct = low_cpu_pct
        self.high_ram_pct = high_ram_pct
        self.low_ram_pct = low_ram_pct
        self.tighten_factor = tighten_factor

        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._is_tightened = False
        self._tighten_count = 0
        self._relax_count = 0

        # Latest metrics (read without lock for dashboard)
        self.current_cpu_pct: float = 0.0
        self.current_ram_pct: float = 0.0

    def start(self) -> None:
        """Start the background monitoring thread."""
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._monitor_loop,
            daemon=True,
            name="orian-system-monitor",
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop the monitoring thread."""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=3.0)

    def _monitor_loop(self) -> None:
        """Main monitoring loop."""
        while not self._stop_event.is_set():
            cpu = psutil.cpu_percent(interval=None)
            ram = psutil.virtual_memory().percent

            self.current_cpu_pct = cpu
            self.current_ram_pct = ram

            over_limit = cpu > self.high_cpu_pct or ram > self.high_ram_pct
            under_limit = cpu < self.low_cpu_pct and ram < self.low_ram_pct

            if over_limit and not self._is_tightened:
                self._lanes.tighten(self.tighten_factor)
                self._is_tightened = True
                self._tighten_count += 1

            elif under_limit and self._is_tightened:
                self._lanes.relax()
                self._is_tightened = False
                self._relax_count += 1

            time.sleep(self.poll_interval)

    def get_metrics(self) -> dict:
        """Return current system metrics."""
        return {
            "cpu_pct": self.current_cpu_pct,
            "ram_pct": self.current_ram_pct,
            "is_tightened": self._is_tightened,
            "tighten_count": self._tighten_count,
            "relax_count": self._relax_count,
        }
