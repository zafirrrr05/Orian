"""
rope.py — Rotary Positional Embeddings (RoPE).

RoPE encodes position information by rotating query and key vectors
by position-dependent angles. Unlike learned positional embeddings,
RoPE naturally generalizes to longer sequences.

Reference: "RoFormer: Enhanced Transformer with Rotary Position Embedding"
           Su et al., 2021 — https://arxiv.org/abs/2104.09864

Used by TinyLlama (and most modern LLMs). GPT-2 uses learned positional
embeddings (wpe) instead and does not need this module.
"""

import numpy as np


def _precompute_freqs(
    head_dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Precompute cosine and sine frequency matrices for RoPE.

    Args:
        head_dim:    Dimension per attention head (must be even)
        max_seq_len: Maximum sequence length to precompute for
        theta:       Base for frequency computation (default 10000.0)

    Returns:
        (cos, sin) each of shape (max_seq_len, head_dim)
    """
    assert head_dim % 2 == 0, f"head_dim must be even, got {head_dim}"

    # Compute inverse frequencies: 1 / theta^(2i/d) for i in [0, d/2)
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))

    # Position indices
    positions = np.arange(max_seq_len, dtype=np.float32)

    # Outer product: (max_seq_len, head_dim/2)
    freqs = np.outer(positions, inv_freq)

    # Duplicate for full head_dim: (max_seq_len, head_dim)
    freqs_full = np.concatenate([freqs, freqs], axis=-1)

    return np.cos(freqs_full), np.sin(freqs_full)


def _rotate_half(x: np.ndarray) -> np.ndarray:
    """
    Rotate the second half of x into the first half's place, negating it.

    For x of shape (..., head_dim):
      x1 = x[..., :head_dim/2]
      x2 = x[..., head_dim/2:]
      result = [-x2, x1]

    This implements the rotation matrix multiplication in a vectorized form.
    """
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return np.concatenate([-x2, x1], axis=-1)


def apply_rope(
    q: np.ndarray,
    k: np.ndarray,
    position_ids: np.ndarray,
    theta: float = 10000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Apply Rotary Positional Embeddings to query and key tensors.

    Args:
        q:            Query tensor of shape (batch, n_heads, seq_len, head_dim)
        k:            Key tensor of shape (batch, n_kv_heads, seq_len, head_dim)
        position_ids: Position indices of shape (seq_len,) or (batch, seq_len)
        theta:        RoPE base frequency (default 10000.0)

    Returns:
        (q_rotated, k_rotated) with same shapes as inputs
    """
    head_dim = q.shape[-1]
    seq_len = q.shape[-2]

    # Precompute for this sequence length
    cos_all, sin_all = _precompute_freqs(head_dim, seq_len + int(position_ids.max()) + 1, theta)

    # Gather cos/sin for the actual positions
    flat_ids = position_ids.flatten() if position_ids.ndim > 1 else position_ids
    cos = cos_all[flat_ids]  # (seq_len, head_dim)
    sin = sin_all[flat_ids]  # (seq_len, head_dim)

    # Reshape for broadcasting: (1, 1, seq_len, head_dim)
    cos = cos[np.newaxis, np.newaxis, :, :]
    sin = sin[np.newaxis, np.newaxis, :, :]

    q_rotated = q * cos + _rotate_half(q) * sin
    k_rotated = k * cos + _rotate_half(k) * sin

    return q_rotated.astype(q.dtype), k_rotated.astype(k.dtype)


def apply_rope_single(
    x: np.ndarray,
    position_ids: np.ndarray,
    theta: float = 10000.0,
) -> np.ndarray:
    """
    Apply RoPE to a single tensor (Q or K) without pairing.

    Args:
        x:            Tensor of shape (batch, n_heads, seq_len, head_dim)
        position_ids: Shape (seq_len,)
        theta:        RoPE base frequency

    Returns:
        Rotated tensor of same shape
    """
    head_dim = x.shape[-1]
    seq_len = x.shape[-2]
    max_pos = int(position_ids.max()) + 1
    cos_all, sin_all = _precompute_freqs(head_dim, max(seq_len, max_pos) + 1, theta)

    cos = cos_all[position_ids][np.newaxis, np.newaxis, :, :]
    sin = sin_all[position_ids][np.newaxis, np.newaxis, :, :]

    return (x * cos + _rotate_half(x) * sin).astype(x.dtype)
