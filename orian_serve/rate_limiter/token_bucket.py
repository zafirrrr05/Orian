"""
token_bucket.py — Token bucket rate limiting algorithm.

The token bucket is filled at a constant refill rate. Each request
consumes tokens proportional to its cost. If the bucket doesn't have
enough tokens, the request is throttled.

This smooths bursty traffic while allowing short bursts up to capacity.
"""

import threading
import time


class TokenBucket:
    """
    Token bucket rate limiter.

    Tokens refill at `refill_rate` per second up to `capacity`.
    A request consuming `cost` tokens is allowed if tokens >= cost.

    Thread-safe.

    Usage:
        bucket = TokenBucket(capacity=100, refill_rate=10)
        if bucket.consume(cost=5):
            # request allowed
        else:
            # request throttled
    """

    def __init__(
        self,
        capacity: float = 100.0,
        refill_rate: float = 10.0,
    ) -> None:
        """
        Args:
            capacity:    Maximum tokens the bucket can hold
            refill_rate: Tokens added per second
        """
        self.capacity = capacity
        self.refill_rate = refill_rate
        self._tokens = capacity
        self._last_refill = time.monotonic()
        self._lock = threading.Lock()
        self._total_allowed = 0
        self._total_throttled = 0

    def consume(self, cost: float = 1.0) -> bool:
        """
        Attempt to consume `cost` tokens.

        Args:
            cost: Number of tokens to consume (default 1.0)

        Returns:
            True if allowed, False if throttled
        """
        with self._lock:
            self._refill()
            if self._tokens >= cost:
                self._tokens -= cost
                self._total_allowed += 1
                return True
            self._total_throttled += 1
            return False

    def _refill(self) -> None:
        """Add tokens based on elapsed time since last refill."""
        now = time.monotonic()
        elapsed = now - self._last_refill
        added = elapsed * self.refill_rate
        self._tokens = min(self.capacity, self._tokens + added)
        self._last_refill = now

    def tighten(self, factor: float = 0.8) -> None:
        """
        Reduce refill rate by `factor` (e.g. 0.8 = reduce by 20%).

        Called by SystemMonitor when CPU/RAM is high.

        Args:
            factor: Multiplier applied to refill_rate (0 < factor < 1)
        """
        with self._lock:
            self.refill_rate *= factor

    def relax(self, original_rate: float) -> None:
        """
        Restore refill rate to the original value.

        Called by SystemMonitor when system load recovers.

        Args:
            original_rate: Rate to restore to
        """
        with self._lock:
            self.refill_rate = original_rate

    @property
    def tokens(self) -> float:
        with self._lock:
            self._refill()
            return self._tokens

    @property
    def total_allowed(self) -> int:
        return self._total_allowed

    @property
    def total_throttled(self) -> int:
        return self._total_throttled

    @property
    def throttle_rate(self) -> float:
        total = self._total_allowed + self._total_throttled
        return self._total_throttled / total if total > 0 else 0.0
