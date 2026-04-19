"""
memory_manager.py — Budget-aware KV cache memory manager.

Monitors total KV cache memory usage and triggers eviction when the
configured budget is exceeded. Uses a sliding window eviction strategy:
when over budget, evicts the oldest tokens to stay within limits.

This is critical for long-context generation on CPU where RAM is the
primary bottleneck.
"""

import numpy as np
from orian_infer.kv_cache.cache import KVCache


class MemoryManager:
    """
    Manages KV cache memory usage with configurable budget enforcement.

    When the cache exceeds the configured budget, evict_if_needed()
    removes the oldest tokens to bring memory usage back under budget.

    Usage:
        manager = MemoryManager(budget_bytes=2 * 1024**3)  # 2GB
        cache = KVCache(n_layers=12)

        # After each token generation:
        manager.evict_if_needed(cache)
    """

    def __init__(
        self,
        budget_bytes: int = 2 * 1024 ** 3,
        evict_fraction: float = 0.25,
    ) -> None:
        """
        Args:
            budget_bytes:    Maximum cache size in bytes (default: 2GB)
            evict_fraction:  When evicting, remove this fraction of
                             cached tokens (default: 25%)
        """
        self.budget_bytes = budget_bytes
        self.evict_fraction = evict_fraction
        self._total_evicted: int = 0

    def is_over_budget(self, cache: KVCache) -> bool:
        """Return True if the cache exceeds the memory budget."""
        return cache.bytes_used > self.budget_bytes

    def evict_if_needed(self, cache: KVCache) -> int:
        """
        Evict oldest tokens if the cache is over budget.

        Args:
            cache: The KVCache to manage

        Returns:
            Number of tokens evicted (0 if no eviction was needed)
        """
        if not self.is_over_budget(cache):
            return 0

        seq_len = cache.seq_len
        n_evict = max(1, int(seq_len * self.evict_fraction))
        cache.evict_oldest(n_evict)
        self._total_evicted += n_evict
        return n_evict

    def estimate_token_bytes(
        self,
        n_layers: int,
        n_kv_heads: int,
        head_dim: int,
        batch_size: int = 1,
        dtype: np.dtype = np.dtype("float32"),
    ) -> int:
        """
        Estimate how many bytes a single token adds to the cache.

        Each token adds K and V vectors for every layer:
          bytes_per_token = 2 * n_layers * n_kv_heads * head_dim * dtype_bytes

        Args:
            n_layers:   Number of transformer layers
            n_kv_heads: Number of KV attention heads
            head_dim:   Dimension per head
            batch_size: Batch size (default 1)
            dtype:      Array dtype (default float32)

        Returns:
            Bytes per token
        """
        dtype_bytes = np.dtype(dtype).itemsize
        return 2 * n_layers * batch_size * n_kv_heads * head_dim * dtype_bytes

    def max_tokens_in_budget(
        self,
        n_layers: int,
        n_kv_heads: int,
        head_dim: int,
        batch_size: int = 1,
        dtype: np.dtype = np.dtype("float32"),
    ) -> int:
        """
        Compute the maximum number of tokens that fit in the memory budget.

        Args:
            n_layers:   Number of transformer layers
            n_kv_heads: Number of KV attention heads
            head_dim:   Dimension per head
            batch_size: Batch size
            dtype:      Array dtype

        Returns:
            Maximum token count that fits within budget_bytes
        """
        bytes_per_token = self.estimate_token_bytes(
            n_layers, n_kv_heads, head_dim, batch_size, dtype
        )
        if bytes_per_token == 0:
            return 0
        return self.budget_bytes // bytes_per_token

    @property
    def total_evicted(self) -> int:
        """Total tokens evicted since this manager was created."""
        return self._total_evicted

    def budget_mb(self) -> float:
        """Budget in megabytes."""
        return self.budget_bytes / 1024 / 1024

    def __repr__(self) -> str:
        return (
            f"MemoryManager(budget={self.budget_mb():.0f}MB, "
            f"evict_fraction={self.evict_fraction:.0%}, "
            f"total_evicted={self._total_evicted})"
        )
