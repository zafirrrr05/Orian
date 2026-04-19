"""
test_batching.py — Tests for RequestQueue, BatchBudget, and BatchScheduler.
"""

import time
import threading
import numpy as np
import pytest
from orian_infer.batching.queue import RequestQueue, InferenceRequest
from orian_infer.batching.budget import BatchBudget


class TestInferenceRequest:
    def test_set_and_wait_result(self):
        req = InferenceRequest(prompt="hello", max_tokens=10)
        threading.Timer(0.05, lambda: req.set_result("world")).start()
        result = req.wait(timeout=2.0)
        assert result == "world"

    def test_wait_timeout_raises(self):
        req = InferenceRequest(prompt="hello", max_tokens=10)
        with pytest.raises(TimeoutError):
            req.wait(timeout=0.05)

    def test_set_error_raises_on_wait(self):
        req = InferenceRequest(prompt="hello", max_tokens=10)
        req.set_error(ValueError("boom"))
        with pytest.raises(RuntimeError):
            req.wait(timeout=1.0)

    def test_priority_ordering(self):
        low = InferenceRequest(prompt="a", priority=0)
        high = InferenceRequest(prompt="b", priority=1)
        assert high < low  # high priority sorts first


class TestRequestQueue:
    def test_put_returns_request(self):
        q = RequestQueue()
        req = q.put("hello", max_tokens=10)
        assert isinstance(req, InferenceRequest)

    def test_get_batch_returns_items(self):
        q = RequestQueue()
        q.put("a", max_tokens=10)
        q.put("b", max_tokens=10)
        batch = q.get_batch(max_batch_size=8, timeout=0.5)
        assert len(batch) == 2

    def test_high_priority_served_first(self):
        q = RequestQueue()
        q.put("low", priority=0)
        q.put("high", priority=1)
        batch = q.get_batch(max_batch_size=2, timeout=0.5)
        assert batch[0].priority == 1

    def test_max_batch_size_respected(self):
        q = RequestQueue()
        for i in range(10):
            q.put(f"prompt {i}")
        batch = q.get_batch(max_batch_size=4, timeout=0.5)
        assert len(batch) <= 4

    def test_empty_queue_returns_empty(self):
        q = RequestQueue()
        batch = q.get_batch(max_batch_size=8, timeout=0.05)
        assert batch == []

    def test_total_submitted_tracks(self):
        q = RequestQueue()
        q.put("a")
        q.put("b")
        q.put("c")
        assert q.total_submitted == 3

    def test_qsize(self):
        q = RequestQueue()
        q.put("a")
        q.put("b")
        assert q.qsize() == 2


class TestBatchBudget:
    def _encode(self, text: str) -> list[int]:
        """Simple test tokenizer: one token per word."""
        return text.split()

    def test_all_accepted_under_budget(self):
        budget = BatchBudget(max_tokens=1000)
        requests = [InferenceRequest(prompt="hello world", max_tokens=10) for _ in range(5)]
        accepted, rejected = budget.filter(requests, self._encode)
        assert len(accepted) == 5
        assert len(rejected) == 0

    def test_some_rejected_over_budget(self):
        budget = BatchBudget(max_tokens=15)
        # Each request costs ~12 tokens (2 prompt + 10 max)
        requests = [InferenceRequest(prompt="hello world", max_tokens=10) for _ in range(3)]
        accepted, rejected = budget.filter(requests, self._encode)
        assert len(accepted) >= 1
        assert len(accepted) + len(rejected) == 3

    def test_estimate_cost(self):
        budget = BatchBudget()
        requests = [InferenceRequest(prompt="hello world", max_tokens=10)]
        cost = budget.estimate_cost(requests, self._encode)
        assert cost == 12  # 2 prompt tokens + 10 max_tokens

    def test_pad_sequences_same_length(self):
        budget = BatchBudget()
        seqs = [[1, 2, 3], [4, 5], [6]]
        padded, mask = budget.pad_sequences(seqs, pad_token_id=0)
        assert padded.shape == (3, 3)
        assert mask.shape == (3, 3)

    def test_pad_sequences_mask_correct(self):
        budget = BatchBudget()
        seqs = [[1, 2], [3]]
        padded, mask = budget.pad_sequences(seqs, pad_token_id=0)
        assert mask[0, 0] == 1 and mask[0, 1] == 1
        assert mask[1, 0] == 1 and mask[1, 1] == 0

    def test_pad_sequences_values_correct(self):
        budget = BatchBudget()
        seqs = [[10, 20], [30]]
        padded, _ = budget.pad_sequences(seqs, pad_token_id=99)
        assert padded[0, 0] == 10
        assert padded[0, 1] == 20
        assert padded[1, 0] == 30
        assert padded[1, 1] == 99
