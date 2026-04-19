"""
analytics.py — Cache analytics: per-layer hit rate, miss rate, latency saved.

Aggregates metrics from both ExactCache (L1) and SemanticCache (L2)
into a single structured report used by the terminal dashboard.
"""

import time
import threading
from dataclasses import dataclass, field


@dataclass
class CacheLayerStats:
    """Statistics for a single cache layer."""
    name: str
    hits: int = 0
    misses: int = 0
    latency_saved_ms: float = 0.0

    @property
    def total(self) -> int:
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        return self.hits / self.total if self.total > 0 else 0.0

    @property
    def miss_rate(self) -> float:
        return 1.0 - self.hit_rate


class CacheAnalytics:
    """
    Tracks and reports cache performance metrics across L1 and L2.

    Thread-safe. Designed to be updated on every request and queried
    by the terminal dashboard every second.

    Usage:
        analytics = CacheAnalytics()
        analytics.record_l1_hit(latency_saved_ms=120.0)
        analytics.record_l2_miss()
        report = analytics.report()
    """

    def __init__(self, avg_inference_ms: float = 500.0) -> None:
        """
        Args:
            avg_inference_ms: Estimated inference latency in ms — used
                              to compute latency saved on cache hits.
        """
        self.avg_inference_ms = avg_inference_ms
        self._l1 = CacheLayerStats(name="L1 Exact")
        self._l2 = CacheLayerStats(name="L2 Semantic")
        self._lock = threading.Lock()
        self._start_time = time.time()

    # ── Recording methods ──────────────────────────────────────────────────────

    def record_l1_hit(self, latency_saved_ms: float | None = None) -> None:
        saved = latency_saved_ms if latency_saved_ms is not None else self.avg_inference_ms
        with self._lock:
            self._l1.hits += 1
            self._l1.latency_saved_ms += saved

    def record_l1_miss(self) -> None:
        with self._lock:
            self._l1.misses += 1

    def record_l2_hit(self, latency_saved_ms: float | None = None) -> None:
        saved = latency_saved_ms if latency_saved_ms is not None else self.avg_inference_ms
        with self._lock:
            self._l2.hits += 1
            self._l2.latency_saved_ms += saved

    def record_l2_miss(self) -> None:
        with self._lock:
            self._l2.misses += 1

    # ── Reporting ──────────────────────────────────────────────────────────────

    def report(self) -> dict:
        """
        Return a structured dict of cache metrics.

        Returns:
            Dict with l1, l2, and combined statistics
        """
        with self._lock:
            total_hits = self._l1.hits + self._l2.hits
            total_requests = self._l1.total + self._l2.misses
            total_saved_ms = self._l1.latency_saved_ms + self._l2.latency_saved_ms
            uptime = time.time() - self._start_time

            return {
                "l1": {
                    "hits": self._l1.hits,
                    "misses": self._l1.misses,
                    "hit_rate": round(self._l1.hit_rate, 4),
                    "latency_saved_ms": round(self._l1.latency_saved_ms, 1),
                },
                "l2": {
                    "hits": self._l2.hits,
                    "misses": self._l2.misses,
                    "hit_rate": round(self._l2.hit_rate, 4),
                    "latency_saved_ms": round(self._l2.latency_saved_ms, 1),
                },
                "combined": {
                    "total_requests": total_requests,
                    "total_hits": total_hits,
                    "overall_hit_rate": round(total_hits / max(total_requests, 1), 4),
                    "total_latency_saved_ms": round(total_saved_ms, 1),
                    "total_latency_saved_s": round(total_saved_ms / 1000, 1),
                    "uptime_seconds": round(uptime, 1),
                },
            }

    def reset(self) -> None:
        """Reset all counters."""
        with self._lock:
            self._l1 = CacheLayerStats(name="L1 Exact")
            self._l2 = CacheLayerStats(name="L2 Semantic")
            self._start_time = time.time()
