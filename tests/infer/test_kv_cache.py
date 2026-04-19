"""
test_kv_cache.py — Tests for KVCache and MemoryManager.

Tests:
  - Cache grows correctly as tokens are appended
  - Full K/V retrieval returns all cached tokens
  - Eviction removes oldest tokens
  - MemoryManager fires eviction when over budget
  - Memory estimation formulas are correct
"""

import numpy as np
import pytest
from orian_infer.kv_cache.cache import KVCache
from orian_infer.kv_cache.memory_manager import MemoryManager


def _make_kv(batch=1, n_heads=4, seq=1, dim=32):
    rng = np.random.default_rng(0)
    k = rng.standard_normal((batch, n_heads, seq, dim)).astype(np.float32)
    v = rng.standard_normal((batch, n_heads, seq, dim)).astype(np.float32)
    return k, v


# ── KVCache tests ──────────────────────────────────────────────────────────────

class TestKVCache:
    def test_initial_seq_len_is_zero(self):
        cache = KVCache(n_layers=12)
        assert cache.seq_len == 0

    def test_update_increases_seq_len(self):
        cache = KVCache(n_layers=12)
        k, v = _make_kv(seq=5)
        cache.update(0, k, v)
        assert cache.seq_len == 5

    def test_multiple_updates_accumulate(self):
        cache = KVCache(n_layers=12)
        for _ in range(10):
            k, v = _make_kv(seq=1)
            cache.update(0, k, v)
        assert cache.seq_len == 10

    def test_get_returns_correct_shape(self):
        cache = KVCache(n_layers=12)
        k1, v1 = _make_kv(seq=3)
        k2, v2 = _make_kv(seq=2)
        cache.update(0, k1, v1)
        cache.update(0, k2, v2)
        k_full, v_full = cache.get(0)
        assert k_full.shape == (1, 4, 5, 32)
        assert v_full.shape == (1, 4, 5, 32)

    def test_get_preserves_values(self):
        cache = KVCache(n_layers=4)
        k, v = _make_kv(seq=4)
        cache.update(0, k, v)
        k_out, v_out = cache.get(0)
        np.testing.assert_array_equal(k_out, k)
        np.testing.assert_array_equal(v_out, v)

    def test_get_missing_layer_raises(self):
        cache = KVCache(n_layers=12)
        with pytest.raises(KeyError):
            cache.get(5)

    def test_has_returns_false_before_update(self):
        cache = KVCache(n_layers=12)
        assert cache.has(0) is False

    def test_has_returns_true_after_update(self):
        cache = KVCache(n_layers=12)
        k, v = _make_kv()
        cache.update(0, k, v)
        assert cache.has(0) is True

    def test_bytes_used_increases(self):
        cache = KVCache(n_layers=12)
        assert cache.bytes_used == 0
        k, v = _make_kv(seq=10)
        cache.update(0, k, v)
        assert cache.bytes_used > 0

    def test_clear_resets_cache(self):
        cache = KVCache(n_layers=12)
        k, v = _make_kv(seq=5)
        cache.update(0, k, v)
        cache.clear()
        assert cache.seq_len == 0
        assert cache.bytes_used == 0

    def test_evict_oldest_removes_tokens(self):
        cache = KVCache(n_layers=4)
        k, v = _make_kv(seq=10)
        cache.update(0, k, v)
        cache.evict_oldest(3)
        assert cache.seq_len == 7

    def test_evict_oldest_removes_correct_values(self):
        """After evicting 2 oldest, remaining values should be the newest ones."""
        cache = KVCache(n_layers=4)
        k = np.arange(8, dtype=np.float32).reshape(1, 1, 8, 1)
        v = np.zeros_like(k)
        cache.update(0, k, v)
        cache.evict_oldest(2)
        k_out, _ = cache.get(0)
        # First 2 positions should be gone; values start at 2
        np.testing.assert_array_equal(k_out[0, 0, :, 0], np.arange(2, 8, dtype=np.float32))

    def test_multiple_layers(self):
        cache = KVCache(n_layers=4)
        for layer in range(4):
            k, v = _make_kv(seq=5)
            cache.update(layer, k, v)
        for layer in range(4):
            k_out, v_out = cache.get(layer)
            assert k_out.shape[2] == 5


# ── MemoryManager tests ────────────────────────────────────────────────────────

class TestMemoryManager:
    def test_not_over_budget_empty_cache(self):
        manager = MemoryManager(budget_bytes=1024 * 1024 * 100)
        cache = KVCache(n_layers=4)
        assert manager.is_over_budget(cache) is False

    def test_evict_if_needed_no_eviction_under_budget(self):
        manager = MemoryManager(budget_bytes=1024 * 1024 * 100)
        cache = KVCache(n_layers=4)
        k, v = _make_kv(seq=5)
        cache.update(0, k, v)
        evicted = manager.evict_if_needed(cache)
        assert evicted == 0

    def test_evict_fires_when_over_budget(self):
        """Set a tiny budget so any cache triggers eviction."""
        manager = MemoryManager(budget_bytes=1, evict_fraction=0.5)
        cache = KVCache(n_layers=4)
        k, v = _make_kv(seq=20)
        cache.update(0, k, v)
        evicted = manager.evict_if_needed(cache)
        assert evicted > 0
        assert cache.seq_len < 20

    def test_total_evicted_tracks_cumulative(self):
        manager = MemoryManager(budget_bytes=1, evict_fraction=0.5)
        cache = KVCache(n_layers=4)
        k, v = _make_kv(seq=20)
        cache.update(0, k, v)
        manager.evict_if_needed(cache)
        assert manager.total_evicted > 0

    def test_estimate_token_bytes(self):
        manager = MemoryManager()
        # 2 (K+V) * n_layers * batch * n_kv_heads * head_dim * 4 bytes
        expected = 2 * 12 * 1 * 8 * 64 * 4
        result = manager.estimate_token_bytes(
            n_layers=12, n_kv_heads=8, head_dim=64, batch_size=1
        )
        assert result == expected

    def test_max_tokens_in_budget(self):
        manager = MemoryManager(budget_bytes=1024 * 1024)  # 1MB
        bytes_per_token = manager.estimate_token_bytes(
            n_layers=12, n_kv_heads=4, head_dim=32
        )
        expected_max = 1024 * 1024 // bytes_per_token
        result = manager.max_tokens_in_budget(
            n_layers=12, n_kv_heads=4, head_dim=32
        )
        assert result == expected_max
