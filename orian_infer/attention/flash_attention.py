"""
flash_attention.py — Flash Attention and naive attention in pure NumPy.

Implements two attention functions:
  1. naive_attention  — standard O(N²) attention, materializes full matrix
  2. flash_attention  — tiled IO-aware attention (Dao et al., 2022)
                        never materializes the full N×N attention matrix

Both produce numerically identical outputs (within floating-point tolerance).
flash_attention uses online softmax to accumulate results tile by tile,
keeping memory usage proportional to tile_size rather than seq_len².

Reference: "FlashAttention: Fast and Memory-Efficient Exact Attention with
            IO-Awareness", Dao et al., NeurIPS 2022
            https://arxiv.org/abs/2205.14135
"""

import numpy as np


def naive_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    mask: np.ndarray | None = None,
    scale: float | None = None,
) -> np.ndarray:
    """
    Standard scaled dot-product attention.

    Materializes the full (seq_len × seq_len) attention matrix.
    Used as the correctness oracle for validating flash_attention.

    Args:
        q:     Query  shape (batch, n_heads, seq_len, head_dim)
        k:     Key    shape (batch, n_kv_heads, seq_len, head_dim)
        v:     Value  shape (batch, n_kv_heads, seq_len, head_dim)
        mask:  Optional additive mask (batch, n_heads, seq_len, seq_len)
               with 0.0 = attend, -inf = block
        scale: Scale factor (default: 1/sqrt(head_dim))

    Returns:
        Output of shape (batch, n_heads, seq_len, head_dim)
    """
    head_dim = q.shape[-1]
    if scale is None:
        scale = np.float32(1.0 / np.sqrt(head_dim))

    # Handle grouped-query attention: broadcast KV heads to match Q heads
    n_heads = q.shape[1]
    n_kv_heads = k.shape[1]
    if n_kv_heads != n_heads:
        assert n_heads % n_kv_heads == 0
        repeat = n_heads // n_kv_heads
        k = np.repeat(k, repeat, axis=1)
        v = np.repeat(v, repeat, axis=1)

    # (batch, n_heads, seq_len, seq_len)
    scores = np.matmul(q, k.transpose(0, 1, 3, 2)) * scale

    if mask is not None:
        scores = scores + mask

    # Numerically stable softmax along last axis
    scores = scores - scores.max(axis=-1, keepdims=True)
    attn_weights = np.exp(scores).astype(np.float32)
    attn_weights = attn_weights / (attn_weights.sum(axis=-1, keepdims=True) + np.float32(1e-10))

    # (batch, n_heads, seq_len, head_dim)
    out = np.matmul(attn_weights, v)
    return out.astype(np.float32)


def flash_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    mask: np.ndarray | None = None,
    scale: float | None = None,
    tile_size: int = 64,
) -> np.ndarray:
    """
    Tiled Flash Attention — IO-aware, never materializes full N×N matrix.

    Splits Q into row tiles and K/V into column tiles. For each (row_tile,
    col_tile) pair, computes a partial attention score and accumulates into
    the output using the online softmax algorithm. Memory usage is O(N·d)
    instead of O(N²).

    The output is mathematically identical to naive_attention.

    Args:
        q:         Query  shape (batch, n_heads, seq_len, head_dim)
        k:         Key    shape (batch, n_kv_heads, seq_len, head_dim)
        v:         Value  shape (batch, n_kv_heads, seq_len, head_dim)
        mask:      Optional additive mask (seq_len, seq_len) or
                   (batch, n_heads, seq_len, seq_len)
        scale:     Scale factor (default: 1/sqrt(head_dim))
        tile_size: Number of rows/cols per tile (SRAM budget parameter)

    Returns:
        Output of shape (batch, n_heads, seq_len, head_dim)
    """
    batch, n_heads, seq_len, head_dim = q.shape
    n_kv_heads = k.shape[1]

    if scale is None:
        scale = 1.0 / np.sqrt(head_dim)

    # Handle grouped-query attention
    if n_kv_heads != n_heads:
        assert n_heads % n_kv_heads == 0
        repeat = n_heads // n_kv_heads
        k = np.repeat(k, repeat, axis=1)
        v = np.repeat(v, repeat, axis=1)

    # Output accumulator and online softmax statistics
    out = np.zeros_like(q)                              # (B, H, N, d)
    l = np.zeros((batch, n_heads, seq_len, 1))          # running sum of exp
    m = np.full((batch, n_heads, seq_len, 1), -np.inf)  # running max

    n_tiles_q = (seq_len + tile_size - 1) // tile_size
    n_tiles_kv = (seq_len + tile_size - 1) // tile_size

    for i in range(n_tiles_q):
        q_start = i * tile_size
        q_end = min(q_start + tile_size, seq_len)
        q_tile = q[:, :, q_start:q_end, :]       # (B, H, Tq, d)

        # Slice running stats for this Q tile
        m_i = m[:, :, q_start:q_end, :]          # (B, H, Tq, 1)
        l_i = l[:, :, q_start:q_end, :]          # (B, H, Tq, 1)
        out_i = out[:, :, q_start:q_end, :]      # (B, H, Tq, d)

        for j in range(n_tiles_kv):
            kv_start = j * tile_size
            kv_end = min(kv_start + tile_size, seq_len)
            k_tile = k[:, :, kv_start:kv_end, :]  # (B, H, Tkv, d)
            v_tile = v[:, :, kv_start:kv_end, :]  # (B, H, Tkv, d)

            # Compute raw scores for this tile
            # (B, H, Tq, Tkv)
            s = np.matmul(q_tile, k_tile.transpose(0, 1, 3, 2)) * scale

            # Apply mask slice if provided
            if mask is not None:
                if mask.ndim == 2:
                    s = s + mask[q_start:q_end, kv_start:kv_end]
                else:
                    s = s + mask[:, :, q_start:q_end, kv_start:kv_end]

            # Online softmax update
            m_new = np.maximum(m_i, s.max(axis=-1, keepdims=True))

            # Rescale previous output and l by exp(m_old - m_new)
            rescale = np.exp(m_i - m_new)
            l_new = rescale * l_i + np.exp(s - m_new).sum(axis=-1, keepdims=True)

            # Compute attention weights for this tile
            attn = np.exp(s - m_new)  # (B, H, Tq, Tkv)

            # Accumulate output
            out_i = rescale * out_i + np.matmul(attn, v_tile)

            m_i = m_new
            l_i = l_new

        # Normalize by running sum
        out[:, :, q_start:q_end, :] = out_i / (l_i + 1e-10)
        m[:, :, q_start:q_end, :] = m_i
        l[:, :, q_start:q_end, :] = l_i

    return out
