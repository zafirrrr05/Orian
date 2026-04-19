"""
priority_lanes.py — Two-lane priority routing for rate limiting.

High-priority requests (e.g. paid users, internal APIs) get a larger,
faster-refilling token bucket. Standard requests share a smaller bucket.
"""

from orian_serve.rate_limiter.token_bucket import TokenBucket
from orian_serve.rate_limiter.cost_estimator import CostEstimator


class PriorityLanes:
    """
    Two-lane rate limiter: high-priority and standard.

    High-priority lane: 2× capacity, 2× refill rate.
    Standard lane: base capacity and refill rate.

    Usage:
        lanes = PriorityLanes(base_capacity=100, base_refill_rate=10)
        allowed = lanes.consume(cost=5, high_priority=True)
    """

    def __init__(
        self,
        base_capacity: float = 100.0,
        base_refill_rate: float = 10.0,
    ) -> None:
        self._standard = TokenBucket(
            capacity=base_capacity,
            refill_rate=base_refill_rate,
        )
        self._high = TokenBucket(
            capacity=base_capacity * 2,
            refill_rate=base_refill_rate * 2,
        )
        self._base_refill_rate = base_refill_rate
        self._estimator = CostEstimator()

    def consume(self, cost: float = 1.0, high_priority: bool = False) -> bool:
        """
        Consume tokens from the appropriate lane.

        Args:
            cost:          Token cost of the request
            high_priority: If True, use the high-priority lane

        Returns:
            True if allowed, False if throttled
        """
        bucket = self._high if high_priority else self._standard
        return bucket.consume(cost)

    def consume_for_prompt(
        self,
        prompt: str,
        max_tokens: int = 100,
        high_priority: bool = False,
    ) -> bool:
        """
        Estimate cost from prompt and consume from appropriate lane.

        Args:
            prompt:        Input prompt string
            max_tokens:    Max generation tokens
            high_priority: High-priority flag

        Returns:
            True if allowed, False if throttled
        """
        cost = self._estimator.estimate(prompt, max_tokens)
        return self.consume(float(cost), high_priority)

    def tighten(self, factor: float = 0.8) -> None:
        """Reduce refill rates on both lanes (called by SystemMonitor)."""
        self._standard.tighten(factor)
        self._high.tighten(factor)

    def relax(self) -> None:
        """Restore refill rates to original values."""
        self._standard.relax(self._base_refill_rate)
        self._high.relax(self._base_refill_rate * 2)

    @property
    def standard_throttle_rate(self) -> float:
        return self._standard.throttle_rate

    @property
    def high_throttle_rate(self) -> float:
        return self._high.throttle_rate

    @property
    def total_throttled(self) -> int:
        return self._standard.total_throttled + self._high.total_throttled
