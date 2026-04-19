"""
LLMgate.py — Public LLMGate class: the unified entry point for Orian Serve.

Wires together:
  Rate Limiter → L1 Exact Cache → L2 Semantic Cache → Backend → Analytics → Drift Monitor

Works in two modes:
  1. Library: from orian_serve import LLMGate; gate = LLMGate(backend=engine)
  2. Proxy:   via orian_serve.proxy.server (OpenAI-compatible HTTP server)
"""

import time
from orian_serve.cache.exact_cache import ExactCache
from orian_serve.cache.semantic_cache import SemanticCache
from orian_serve.cache.analytics import CacheAnalytics
from orian_serve.rate_limiter.priority_lanes import PriorityLanes
from orian_serve.rate_limiter.system_monitor import SystemMonitor
from orian_serve.drift.monitor import DriftMonitor
from orian_serve.proxy.router import Router


class LLMGate:
    """
    Production LLM gateway with caching, rate limiting, and drift monitoring.

    Quickstart (library mode):
        from orian_serve import LLMGate
        from orian_infer import Engine

        engine = Engine(model="gpt2", quantize=True)
        gate = LLMGate(backend=engine)
        response = gate.complete("What is the capital of France?")

    Quickstart (wrapping any OpenAI API):
        gate = LLMGate(backend="https://api.openai.com")
        response = gate.complete("Explain transformers.")
    """

    def __init__(
        self,
        backend: "Engine | str",
        cache_threshold: float = 0.92,
        cache_max_size: int = 5000,
        cache_ttl_seconds: float = 3600.0,
        rate_limit_capacity: float = 100.0,
        rate_limit_refill: float = 10.0,
        drift_monitoring: bool = True,
        drift_window_size: int = 200,
        model_name: str = "gpt2",
        start_system_monitor: bool = True,
    ) -> None:
        """
        Args:
            backend:               Engine instance or upstream API URL
            cache_threshold:       Cosine similarity threshold for L2 cache hits
            cache_max_size:        Max entries in semantic cache
            cache_ttl_seconds:     Cache entry TTL in seconds
            rate_limit_capacity:   Token bucket capacity
            rate_limit_refill:     Token bucket refill rate (tokens/sec)
            drift_monitoring:      Enable background drift detection
            drift_window_size:     Rolling window size for drift stats
            model_name:            Model label used in responses
            start_system_monitor:  Start adaptive system load monitor
        """
        self.model_name = model_name

        # ── Router ──────────────────────────────────────────────────────────
        self._router = Router(backend=backend, model=model_name)

        # ── Cache layers ────────────────────────────────────────────────────
        self._l1 = ExactCache(max_size=cache_max_size, ttl_seconds=cache_ttl_seconds)
        self._l2 = SemanticCache(
            threshold=cache_threshold,
            max_size=cache_max_size,
            ttl_seconds=cache_ttl_seconds,
        )
        self._analytics = CacheAnalytics()

        # ── Rate limiter ─────────────────────────────────────────────────────
        self._lanes = PriorityLanes(
            base_capacity=rate_limit_capacity,
            base_refill_rate=rate_limit_refill,
        )

        # ── System monitor ───────────────────────────────────────────────────
        self._sys_monitor: SystemMonitor | None = None
        if start_system_monitor:
            self._sys_monitor = SystemMonitor(self._lanes)
            self._sys_monitor.start()

        # ── Drift monitor ────────────────────────────────────────────────────
        self._drift_monitor: DriftMonitor | None = None
        if drift_monitoring:
            self._drift_monitor = DriftMonitor(window_size=drift_window_size)
            self._drift_monitor.start()

        self._total_requests = 0
        self._total_cache_hits = 0

    # ── Public API ─────────────────────────────────────────────────────────────

    def complete(
        self,
        prompt: str,
        max_tokens: int = 100,
        high_priority: bool = False,
    ) -> str:
        """
        Generate a completion for a prompt, routing through cache and rate limiter.

        Args:
            prompt:        Input text
            max_tokens:    Max tokens to generate
            high_priority: Use high-priority rate limit lane

        Returns:
            Generated text string

        Raises:
            RuntimeError: If rate limited
        """
        self._total_requests += 1
        t_start = time.monotonic()

        # ── Rate limit check ─────────────────────────────────────────────────
        if not self._lanes.consume_for_prompt(prompt, max_tokens, high_priority):
            raise RuntimeError("Rate limit exceeded. Please retry after a moment.")

        # ── L1: Exact cache ──────────────────────────────────────────────────
        cached = self._l1.get(prompt)
        if cached is not None:
            elapsed_ms = (time.monotonic() - t_start) * 1000
            self._analytics.record_l1_hit(latency_saved_ms=500.0)
            self._total_cache_hits += 1
            return cached

        self._analytics.record_l1_miss()

        # ── L2: Semantic cache ───────────────────────────────────────────────
        cached = self._l2.get(prompt)
        if cached is not None:
            self._l1.set(prompt, cached)   # promote to L1
            self._analytics.record_l2_hit(latency_saved_ms=500.0)
            self._total_cache_hits += 1
            return cached

        self._analytics.record_l2_miss()

        # ── Backend call ─────────────────────────────────────────────────────
        response = self._router.complete(prompt, max_tokens=max_tokens)

        # ── Write to caches ──────────────────────────────────────────────────
        self._l1.set(prompt, response)
        self._l2.set(prompt, response)

        # ── Drift monitoring ─────────────────────────────────────────────────
        if self._drift_monitor is not None:
            token_ids = [ord(c) % 1000 for c in prompt[:50]]
            self._drift_monitor.record_request(token_ids=token_ids)

        return response

    def metrics(self) -> dict:
        """Return current metrics dict (for dashboard and /v1/metrics endpoint)."""
        cache_report = self._analytics.report()
        sys_metrics = self._sys_monitor.get_metrics() if self._sys_monitor else {}
        drift_status = self._drift_monitor.get_status() if self._drift_monitor else "ok"

        return {
            "cache": cache_report,
            "system": sys_metrics,
            "drift_status": drift_status,
            "total_requests": self._total_requests,
            "total_cache_hits": self._total_cache_hits,
            "overall_hit_rate": (
                self._total_cache_hits / self._total_requests
                if self._total_requests > 0 else 0.0
            ),
        }

    def as_middleware(self) -> "OriGate":
        """Return a FastAPI middleware wrapping this gate. Requires fastapi."""
        try:
            from orian_serve.middleware.gate import OriGate
            return OriGate
        except ImportError:
            raise ImportError(
                "FastAPI is required for middleware mode. "
                "Install with: pip install fastapi uvicorn"
            )

    def stop(self) -> None:
        """Clean up background threads."""
        if self._sys_monitor:
            self._sys_monitor.stop()
        if self._drift_monitor:
            self._drift_monitor.stop()
        self._router.close()
