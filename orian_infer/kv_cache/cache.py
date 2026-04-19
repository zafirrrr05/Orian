"""
cache.py — Incremental Key-Value cache for transformer decoding.

During autoregressive generation, each new token needs to attend to all
previous tokens. Without caching, we'd recompute K and V for all past
tokens on every step — O(N²) total work.

The KV cache stores K and V tensors from all previous steps per layer.
On each new step, we only compute K and V for the new token and append
them to the cache. Attention then runs over (cached + new) K/V pairs.

This reduces decoding from O(N²) to O(N) total compute.
"""

import numpy as np


class KVCache:
    """
    Per-layer Key-Value cache for incremental transformer decoding.

    Stores K and V arrays for each transformer layer. New tokens are
    appended; the full cache is returned for attention computation.

    Usage:
        cache = KVCache(n_layers=12)

        # First token (or batch of tokens)
        cache.update(layer=0, k_new=k0, v_new=v0)

        # Subsequent tokens — retrieve full K/V for attention
        k_full, v_full = cache.get(layer=0)  # includes all past tokens
        past_len = cache.seq_len
    """

    def __init__(self, n_layers: int) -> None:
        """
        Args:
            n_layers: Number of transformer layers
        """
        self.n_layers = n_layers
        # layer_idx → (K_cache, V_cache) arrays
        # K_cache shape: (batch, n_kv_heads, seq_len_so_far, head_dim)
        self._k: dict[int, np.ndarray] = {}
        self._v: dict[int, np.ndarray] = {}

    def update(self, layer: int, k_new: np.ndarray, v_new: np.ndarray) -> None:
        """
        Append new K and V tensors to the cache for a given layer.

        Args:
            layer: Layer index (0-indexed)
            k_new: New key tensor   shape (batch, n_kv_heads, new_len, head_dim)
            v_new: New value tensor shape (batch, n_kv_heads, new_len, head_dim)
        """
        if layer not in self._k:
            self._k[layer] = k_new
            self._v[layer] = v_new
        else:
            self._k[layer] = np.concatenate([self._k[layer], k_new], axis=2)
            self._v[layer] = np.concatenate([self._v[layer], v_new], axis=2)

    def get(self, layer: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Retrieve the full K and V cache for a given layer.

        Args:
            layer: Layer index

        Returns:
            (k_cache, v_cache) — full accumulated tensors

        Raises:
            KeyError: If no cache exists for this layer yet
        """
        if layer not in self._k:
            raise KeyError(f"No cache for layer {layer}. Call update() first.")
        return self._k[layer], self._v[layer]

    def has(self, layer: int) -> bool:
        """Return True if the cache has entries for this layer."""
        return layer in self._k

    @property
    def seq_len(self) -> int:
        """Current number of cached tokens (across all layers, layer 0 used)."""
        if not self._k:
            return 0
        return self._k[next(iter(self._k))].shape[2]

    @property
    def bytes_used(self) -> int:
        """Total bytes consumed by the cache across all layers."""
        total = 0
        for k_arr in self._k.values():
            total += k_arr.nbytes
        for v_arr in self._v.values():
            total += v_arr.nbytes
        return total

    def clear(self) -> None:
        """Clear all cached tensors."""
        self._k.clear()
        self._v.clear()

    def clear_layer(self, layer: int) -> None:
        """Clear the cache for a specific layer."""
        self._k.pop(layer, None)
        self._v.pop(layer, None)

    def evict_oldest(self, n_tokens: int) -> None:
        """
        Evict the oldest n_tokens from the cache (sliding window).

        Removes the first n_tokens positions from all layers.

        Args:
            n_tokens: Number of oldest tokens to remove
        """
        for layer in list(self._k.keys()):
            self._k[layer] = self._k[layer][:, :, n_tokens:, :]
            self._v[layer] = self._v[layer][:, :, n_tokens:, :]

    def __repr__(self) -> str:
        return (
            f"KVCache(n_layers={self.n_layers}, "
            f"seq_len={self.seq_len}, "
            f"bytes_used={self.bytes_used / 1024 / 1024:.2f}MB)"
        )
