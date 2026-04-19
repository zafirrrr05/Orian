"""test_semantic_cache.py — Tests for the L2 semantic similarity cache."""

import pytest
from orian_serve.cache.semantic_cache import SemanticCache


class TestSemanticCache:
    def test_miss_on_empty(self):
        cache = SemanticCache(threshold=0.9)
        assert cache.get("hello world") is None

    def test_exact_match_returns_cached(self):
        cache = SemanticCache(threshold=0.5)
        cache.set("What is France's capital?", "Paris")
        result = cache.get("What is France's capital?")
        assert result == "Paris"

    def test_dissimilar_prompt_is_miss(self):
        cache = SemanticCache(threshold=0.99)
        cache.set("What is France's capital?", "Paris")
        # Completely different topic — should miss at high threshold
        result = cache.get("How do rockets work?")
        assert result is None

    def test_similar_prompt_hits_at_low_threshold(self):
        """At a very low threshold, even different prompts should match."""
        cache = SemanticCache(threshold=0.01)
        cache.set("hello world foo", "cached_response")
        result = cache.get("hello world foo")
        assert result == "cached_response"

    def test_size_increments_on_set(self):
        cache = SemanticCache()
        assert cache.size == 0
        cache.set("prompt 1", "response 1")
        assert cache.size == 1
        cache.set("prompt 2", "response 2")
        assert cache.size == 2

    def test_max_size_respected(self):
        cache = SemanticCache(max_size=3)
        for i in range(5):
            cache.set(f"prompt {i}", f"response {i}")
        assert cache.size == 3

    def test_hit_rate_tracked(self):
        cache = SemanticCache(threshold=0.5)
        cache.set("hello", "world")
        cache.get("hello")   # hit (exact match → high similarity)
        cache.get("zzzzz_no_match_xyz_abc")   # miss
        assert cache.hits >= 1
        assert cache.misses >= 1

    def test_clear_resets(self):
        cache = SemanticCache()
        cache.set("q", "a")
        cache.clear()
        assert cache.size == 0
