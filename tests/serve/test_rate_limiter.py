"""test_rate_limiter.py — Tests for token bucket, leaky bucket, and priority lanes."""

import time
import pytest
from orian_serve.rate_limiter.token_bucket import TokenBucket
from orian_serve.rate_limiter.cost_estimator import CostEstimator
from orian_serve.rate_limiter.priority_lanes import PriorityLanes


class TestTokenBucket:
    def test_allows_when_sufficient_tokens(self):
        bucket = TokenBucket(capacity=100, refill_rate=10)
        assert bucket.consume(cost=5) is True

    def test_throttles_when_empty(self):
        bucket = TokenBucket(capacity=5, refill_rate=0.0001)
        bucket.consume(cost=5)
        assert bucket.consume(cost=1) is False

    def test_refills_over_time(self):
        bucket = TokenBucket(capacity=10, refill_rate=100)
        bucket.consume(cost=10)
        time.sleep(0.15)
        assert bucket.consume(cost=5) is True

    def test_tighten_reduces_refill_rate(self):
        bucket = TokenBucket(capacity=100, refill_rate=10)
        original_rate = bucket.refill_rate
        bucket.tighten(factor=0.5)
        assert bucket.refill_rate == original_rate * 0.5

    def test_relax_restores_rate(self):
        bucket = TokenBucket(capacity=100, refill_rate=10)
        bucket.tighten(factor=0.5)
        bucket.relax(original_rate=10.0)
        assert bucket.refill_rate == 10.0

    def test_throttle_rate_tracked(self):
        bucket = TokenBucket(capacity=1, refill_rate=0.001)
        bucket.consume(cost=1)
        bucket.consume(cost=1)
        assert bucket.total_throttled >= 1

    def test_total_allowed_tracked(self):
        bucket = TokenBucket(capacity=100, refill_rate=10)
        bucket.consume(cost=1)
        bucket.consume(cost=1)
        assert bucket.total_allowed == 2


class TestCostEstimator:
    def test_adds_prompt_tokens_and_max(self):
        est = CostEstimator()
        cost = est.estimate("hello world", max_tokens=10)
        assert cost > 10  # at least max_tokens + something for the prompt

    def test_longer_prompt_higher_cost(self):
        est = CostEstimator()
        short = est.estimate("hi", max_tokens=10)
        long = est.estimate("this is a much longer prompt with many words", max_tokens=10)
        assert long > short

    def test_estimate_batch(self):
        est = CostEstimator()
        costs = est.estimate_batch(["a", "bb", "ccc"], max_tokens_list=[10, 20, 30])
        assert len(costs) == 3
        assert costs[2] > costs[0]

    def test_custom_tokenizer(self):
        def my_tok(text): return text.split()
        est = CostEstimator(tokenizer_fn=my_tok)
        cost = est.estimate("hello world", max_tokens=5)
        assert cost == 7  # 2 prompt tokens + 5 max_tokens


class TestPriorityLanes:
    def test_standard_allowed_under_capacity(self):
        lanes = PriorityLanes(base_capacity=100, base_refill_rate=10)
        assert lanes.consume(cost=5, high_priority=False) is True

    def test_high_priority_allowed(self):
        lanes = PriorityLanes(base_capacity=100, base_refill_rate=10)
        assert lanes.consume(cost=5, high_priority=True) is True

    def test_high_priority_has_larger_capacity(self):
        """High bucket (capacity=200) can absorb more than standard (capacity=100)."""
        lanes = PriorityLanes(base_capacity=50, base_refill_rate=0.001)
        # Drain standard bucket
        for _ in range(60):
            lanes.consume(cost=1, high_priority=False)
        # High-priority should still work
        assert lanes.consume(cost=1, high_priority=True) is True

    def test_tighten_affects_both_lanes(self):
        lanes = PriorityLanes(base_capacity=100, base_refill_rate=10)
        lanes.tighten(factor=0.5)
        assert lanes._standard.refill_rate == 5.0
        assert lanes._high.refill_rate == 10.0  # 2x base, then * 0.5 = 10
