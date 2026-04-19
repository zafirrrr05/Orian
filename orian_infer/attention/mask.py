"""
mask.py — Causal mask generation for autoregressive transformer decoding.

A causal mask ensures that position i can only attend to positions j <= i.
Positions j > i are masked out with -inf so softmax drives them to zero.
"""

import numpy as np


def causal_mask(seq_len: int, dtype: np.dtype = np.float32) -> np.ndarray:
    """
    Generate a causal (lower-triangular) attention mask.

    Returns a (seq_len, seq_len) matrix where:
      - mask[i, j] = 0.0   if j <= i  (attend)
      - mask[i, j] = -inf  if j >  i  (block)

    Args:
        seq_len: Sequence length
        dtype:   Output dtype (default float32)

    Returns:
        np.ndarray of shape (seq_len, seq_len)
    """
    mask = np.full((seq_len, seq_len), float("-inf"), dtype=dtype)
    mask = np.tril(np.zeros((seq_len, seq_len), dtype=dtype)) + np.triu(mask, k=1)
    return mask


def causal_mask_4d(
    batch_size: int,
    n_heads: int,
    seq_len: int,
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    """
    Generate a 4-D causal mask for batched multi-head attention.

    Returns shape (batch_size, n_heads, seq_len, seq_len).

    Args:
        batch_size: Batch size
        n_heads:    Number of attention heads
        seq_len:    Sequence length
        dtype:      Output dtype

    Returns:
        np.ndarray of shape (batch_size, n_heads, seq_len, seq_len)
    """
    base = causal_mask(seq_len, dtype=dtype)
    # Broadcast to (1, 1, seq_len, seq_len) then tile
    mask = base[np.newaxis, np.newaxis, :, :]
    return np.broadcast_to(mask, (batch_size, n_heads, seq_len, seq_len)).copy()


def extend_mask_for_kv_cache(
    past_len: int,
    new_len: int,
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    """
    Generate a mask for incremental decoding with KV cache.

    When past_len tokens are already in the KV cache, new tokens
    can attend to all past tokens but only causally to each other.

    Returns shape (new_len, past_len + new_len) where:
      - All past positions are unmasked (0.0)
      - New positions follow causal masking among themselves

    Args:
        past_len: Number of tokens already in KV cache
        new_len:  Number of new tokens being processed
        dtype:    Output dtype

    Returns:
        np.ndarray of shape (new_len, past_len + new_len)
    """
    total_len = past_len + new_len
    # Start with all -inf
    mask = np.full((new_len, total_len), float("-inf"), dtype=dtype)
    # All past positions are fully visible
    mask[:, :past_len] = 0.0
    # Among new tokens: causal
    causal_part = causal_mask(new_len, dtype=dtype)
    mask[:, past_len:] = causal_part
    return mask
