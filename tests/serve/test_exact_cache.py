"""test_exact_cache.py — Tests for the L1 exact match cache."""

import time
import pytest
from orian_serve.cache.exact_cache import ExactCache


class TestExactCache:
    def test_miss_returns_none(self):
        cache = ExactCache()
        assert cache.get("hello") is None

    def test_set_then_get(self):
        cache = ExactCache()
        cache.set("What is France's capital?", "Paris")
        assert cache.get("What is France's capital?") == "Paris"

    def test_different_prompt_is_miss(self):
        cache = ExactCache()
        cache.set("hello", "world")
        assert cache.get("hello world") is None

    def test_ttl_expires(self):
        cache = ExactCache(ttl_seconds=0.05)
        cache.set("key", "value")
        time.sleep(0.1)
        assert cache.get("key") is None

    def test_lru_eviction(self):
        cache = ExactCache(max_size=3, ttl_seconds=None)
        cache.set("a", "1")
        cache.set("b", "2")
        cache.set("c", "3")
        cache.set("d", "4")  # evicts LRU
        assert cache.size == 3

    def test_invalidate(self):
        cache = ExactCache()
        cache.set("key", "val")
        removed = cache.invalidate("key")
        assert removed is True
        assert cache.get("key") is None

    def test_invalidate_missing(self):
        cache = ExactCache()
        assert cache.invalidate("nonexistent") is False

    def test_hit_rate(self):
        cache = ExactCache()
        cache.set("q", "a")
        cache.get("q")   # hit
        cache.get("x")   # miss
        assert abs(cache.hit_rate - 0.5) < 1e-6

    def test_clear(self):
        cache = ExactCache()
        cache.set("k", "v")
        cache.clear()
        assert cache.size == 0
        assert cache.get("k") is None
