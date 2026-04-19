"""
test_attention.py — Correctness tests for flash attention and mask utilities.

Key assertion: flash_attention output must equal naive_attention output
within floating-point tolerance for all sequence lengths.
"""

import numpy as np
import pytest
from orian_infer.attention.flash_attention import flash_attention, naive_attention
from orian_infer.attention.mask import causal_mask, causal_mask_4d, extend_mask_for_kv_cache


# ── Fixtures ───────────────────────────────────────────────────────────────────

def _random_qkv(batch, n_heads, seq_len, head_dim, seed=42):
    rng = np.random.default_rng(seed)
    q = rng.standard_normal((batch, n_heads, seq_len, head_dim)).astype(np.float32)
    k = rng.standard_normal((batch, n_heads, seq_len, head_dim)).astype(np.float32)
    v = rng.standard_normal((batch, n_heads, seq_len, head_dim)).astype(np.float32)
    return q, k, v


# ── Naive attention tests ─────────────────────────────────────────────────────

class TestNaiveAttention:
    def test_output_shape(self):
        q, k, v = _random_qkv(2, 4, 16, 32)
        out = naive_attention(q, k, v)
        assert out.shape == (2, 4, 16, 32)

    def test_output_dtype_float32(self):
        q, k, v = _random_qkv(1, 1, 8, 16)
        out = naive_attention(q, k, v)
        assert out.dtype == np.float32

    def test_with_causal_mask(self):
        q, k, v = _random_qkv(1, 1, 8, 16)
        mask = causal_mask(8)
        out = naive_attention(q, k, v, mask=mask[np.newaxis, np.newaxis])
        assert out.shape == (1, 1, 8, 16)
        assert np.isfinite(out).all()

    def test_gqa_broadcasts_kv(self):
        """Grouped-query attention: n_kv_heads < n_heads."""
        rng = np.random.default_rng(0)
        q = rng.standard_normal((1, 8, 16, 32)).astype(np.float32)
        k = rng.standard_normal((1, 2, 16, 32)).astype(np.float32)
        v = rng.standard_normal((1, 2, 16, 32)).astype(np.float32)
        out = naive_attention(q, k, v)
        assert out.shape == (1, 8, 16, 32)


# ── Flash attention correctness ───────────────────────────────────────────────

class TestFlashAttentionCorrectness:
    """Flash attention output must match naive within tolerance."""

    TOLERANCE = 1e-4  # float32 accumulation introduces small errors

    @pytest.mark.parametrize("seq_len", [16, 32, 64, 128, 256])
    def test_matches_naive_various_lengths(self, seq_len):
        q, k, v = _random_qkv(1, 4, seq_len, 32)
        expected = naive_attention(q, k, v)
        actual = flash_attention(q, k, v, tile_size=32)
        np.testing.assert_allclose(actual, expected, atol=self.TOLERANCE, rtol=1e-3)

    @pytest.mark.parametrize("tile_size", [16, 32, 64])
    def test_matches_naive_various_tile_sizes(self, tile_size):
        q, k, v = _random_qkv(1, 2, 64, 32)
        expected = naive_attention(q, k, v)
        actual = flash_attention(q, k, v, tile_size=tile_size)
        np.testing.assert_allclose(actual, expected, atol=self.TOLERANCE, rtol=1e-3)

    def test_matches_naive_with_causal_mask(self):
        seq_len = 64
        q, k, v = _random_qkv(1, 4, seq_len, 32)
        mask = causal_mask(seq_len)
        expected = naive_attention(q, k, v, mask=mask[np.newaxis, np.newaxis])
        actual = flash_attention(q, k, v, mask=mask, tile_size=32)
        np.testing.assert_allclose(actual, expected, atol=self.TOLERANCE, rtol=1e-3)

    def test_matches_naive_batch_size_2(self):
        q, k, v = _random_qkv(2, 4, 32, 32)
        expected = naive_attention(q, k, v)
        actual = flash_attention(q, k, v, tile_size=16)
        np.testing.assert_allclose(actual, expected, atol=self.TOLERANCE, rtol=1e-3)

    def test_matches_naive_seq_not_multiple_of_tile(self):
        """Sequence length 50 is not a multiple of tile_size=32."""
        q, k, v = _random_qkv(1, 2, 50, 32)
        expected = naive_attention(q, k, v)
        actual = flash_attention(q, k, v, tile_size=32)
        np.testing.assert_allclose(actual, expected, atol=self.TOLERANCE, rtol=1e-3)

    def test_output_shape(self):
        q, k, v = _random_qkv(2, 8, 64, 64)
        out = flash_attention(q, k, v, tile_size=32)
        assert out.shape == (2, 8, 64, 64)

    def test_output_finite(self):
        q, k, v = _random_qkv(1, 4, 32, 16)
        out = flash_attention(q, k, v)
        assert np.isfinite(out).all()

    def test_gqa_matches_naive(self):
        """GQA: verify flash and naive agree with fewer KV heads."""
        rng = np.random.default_rng(7)
        q = rng.standard_normal((1, 8, 32, 32)).astype(np.float32)
        k = rng.standard_normal((1, 2, 32, 32)).astype(np.float32)
        v = rng.standard_normal((1, 2, 32, 32)).astype(np.float32)
        expected = naive_attention(q, k, v)
        actual = flash_attention(q, k, v, tile_size=16)
        np.testing.assert_allclose(actual, expected, atol=self.TOLERANCE, rtol=1e-3)


# ── Causal mask tests ─────────────────────────────────────────────────────────

class TestCausalMask:
    def test_shape(self):
        mask = causal_mask(8)
        assert mask.shape == (8, 8)

    def test_lower_triangle_is_zero(self):
        mask = causal_mask(6)
        for i in range(6):
            for j in range(i + 1):
                assert mask[i, j] == 0.0, f"mask[{i},{j}] should be 0.0"

    def test_upper_triangle_is_neginf(self):
        mask = causal_mask(6)
        for i in range(6):
            for j in range(i + 1, 6):
                assert np.isinf(mask[i, j]) and mask[i, j] < 0

    def test_4d_shape(self):
        mask = causal_mask_4d(2, 4, 8)
        assert mask.shape == (2, 4, 8, 8)

    def test_kv_cache_mask_shape(self):
        mask = extend_mask_for_kv_cache(past_len=10, new_len=1)
        assert mask.shape == (1, 11)

    def test_kv_cache_mask_past_is_zero(self):
        mask = extend_mask_for_kv_cache(past_len=5, new_len=2)
        assert (mask[:, :5] == 0.0).all()

    def test_kv_cache_mask_new_is_causal(self):
        mask = extend_mask_for_kv_cache(past_len=0, new_len=4)
        expected = causal_mask(4)
        np.testing.assert_array_equal(mask, expected)
