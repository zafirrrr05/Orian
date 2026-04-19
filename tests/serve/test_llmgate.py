"""
test_llmgate.py — Integration tests for LLMGate.

Submits prompts including duplicates and asserts cache hits are returned
without calling the backend.
"""

import pytest
from orian_serve.LLMgate import LLMGate


class MockBackend:
    """Fake backend that counts how many times it was called."""

    def __init__(self, response: str = "mock response"):
        self._response = response
        self.call_count = 0

    def generate(self, prompt: str, max_tokens: int = 100) -> str:
        self.call_count += 1
        return self._response


class TestLLMGate:
    def _make_gate(self, response: str = "test response"):
        backend = MockBackend(response)
        gate = LLMGate(
            backend=backend,
            cache_threshold=0.5,
            start_system_monitor=False,
            drift_monitoring=False,
        )
        return gate, backend

    def test_first_call_reaches_backend(self):
        gate, backend = self._make_gate()
        result = gate.complete("Hello world")
        assert result == "test response"
        assert backend.call_count == 1

    def test_second_identical_call_hits_l1_cache(self):
        gate, backend = self._make_gate()
        gate.complete("Hello world")
        gate.complete("Hello world")
        assert backend.call_count == 1  # second call was a cache hit

    def test_20_prompts_with_duplicates(self):
        gate, backend = self._make_gate()
        prompts = ["prompt A"] * 10 + ["prompt B"] * 10
        for p in prompts:
            gate.complete(p)
        # Backend called at most 2 times (once per unique prompt)
        assert backend.call_count <= 2

    def test_metrics_returns_dict(self):
        gate, _ = self._make_gate()
        gate.complete("test")
        m = gate.metrics()
        assert "cache" in m
        assert "total_requests" in m
        assert m["total_requests"] == 1

    def test_cache_hit_rate_increases_with_duplicates(self):
        gate, _ = self._make_gate()
        for _ in range(5):
            gate.complete("What is Python?")
        m = gate.metrics()
        assert m["total_cache_hits"] >= 4
        assert m["overall_hit_rate"] > 0.5

    def test_stop_does_not_raise(self):
        gate, _ = self._make_gate()
        gate.stop()

    def test_rate_limit_raises_when_bucket_empty(self):
        gate, backend = self._make_gate()
        # Drain the bucket by setting capacity=0 after init
        gate._lanes._standard.capacity = 0
        gate._lanes._standard._tokens = 0
        gate._lanes._high.capacity = 0
        gate._lanes._high._tokens = 0
        with pytest.raises(RuntimeError, match="Rate limit exceeded"):
            gate.complete("anything")

    def test_different_prompts_both_reach_backend(self):
        gate, backend = self._make_gate()
        gate.complete("Prompt one")
        gate.complete("Completely different prompt two")
        assert backend.call_count == 2
