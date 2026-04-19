"""
metrics_store.py — In-memory ring buffer for real-time dashboard metrics.

Stores per-second metric snapshots in a deque. Exposes latest() and
average(window_seconds) for the terminal dashboard to query.
"""

import time
import threading
from collections import deque
from dataclasses import dataclass, field


@dataclass
class MetricSnapshot:
    """A single second's worth of metrics."""
    timestamp: float
    l1_hit_rate: float = 0.0
    l2_hit_rate: float = 0.0
    tokens_saved: int = 0
    requests_throttled: int = 0
    cpu_pct: float = 0.0
    ram_pct: float = 0.0
    drift_status: str = "ok"
    requests_per_second: float = 0.0


class MetricsStore:
    """
    Ring buffer of MetricSnapshot objects.

    Thread-safe. New snapshots are pushed in; old ones fall off the back.

    Usage:
        store = MetricsStore(max_history=300)  # 5 minutes
        store.push(MetricSnapshot(...))
        latest = store.latest()
        avg = store.average(window_seconds=60)
    """

    def __init__(self, max_history: int = 300) -> None:
        self._buffer: deque[MetricSnapshot] = deque(maxlen=max_history)
        self._lock = threading.Lock()

    def push(self, snapshot: MetricSnapshot) -> None:
        with self._lock:
            self._buffer.append(snapshot)

    def latest(self) -> MetricSnapshot | None:
        with self._lock:
            return self._buffer[-1] if self._buffer else None

    def average(self, window_seconds: int = 60) -> MetricSnapshot | None:
        """Return the average of all snapshots within the last window_seconds."""
        cutoff = time.time() - window_seconds
        with self._lock:
            recent = [s for s in self._buffer if s.timestamp >= cutoff]

        if not recent:
            return None

        n = len(recent)
        return MetricSnapshot(
            timestamp=time.time(),
            l1_hit_rate=sum(s.l1_hit_rate for s in recent) / n,
            l2_hit_rate=sum(s.l2_hit_rate for s in recent) / n,
            tokens_saved=sum(s.tokens_saved for s in recent),
            requests_throttled=sum(s.requests_throttled for s in recent),
            cpu_pct=sum(s.cpu_pct for s in recent) / n,
            ram_pct=sum(s.ram_pct for s in recent) / n,
            drift_status=recent[-1].drift_status,
            requests_per_second=sum(s.requests_per_second for s in recent) / n,
        )

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._buffer)
