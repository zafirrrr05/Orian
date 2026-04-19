"""
exact_cache.py — L1 exact match cache using SHA256 hashing.

The fastest possible cache layer: O(1) lookup via dictionary.
Catches perfectly repeated prompts — same string, same response.

This is always checked before the semantic cache (L2).
"""

import hashlib
import time
import threading


class ExactCache:
    """
    SHA256-keyed exact match cache.

    Thread-safe. Supports TTL expiry and size limits.

    Usage:
        cache = ExactCache(max_size=10000, ttl_seconds=3600)
        cache.set("What is France's capital?", "Paris is the capital of France.")
        response = cache.get("What is France's capital?")
        # → "Paris is the capital of France."
    """

    def __init__(
        self,
        max_size: int = 10000,
        ttl_seconds: float | None = 3600.0,
    ) -> None:
        """
        Args:
            max_size:    Maximum entries before LRU eviction
            ttl_seconds: Entry lifetime in seconds (None = no expiry)
        """
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds

        # key → (response, insert_time, last_access_time)
        self._store: dict[str, tuple[str, float, float]] = {}
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0

    def _hash(self, prompt: str) -> str:
        """Compute SHA256 hash of the prompt string."""
        return hashlib.sha256(prompt.encode("utf-8")).hexdigest()

    def get(self, prompt: str) -> str | None:
        """
        Look up a prompt. Returns cached response or None on miss.

        Args:
            prompt: Raw prompt string

        Returns:
            Cached response string, or None if not found / expired
        """
        key = self._hash(prompt)
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self._misses += 1
                return None

            response, insert_time, _ = entry

            # Check TTL
            if self.ttl_seconds is not None:
                age = time.time() - insert_time
                if age > self.ttl_seconds:
                    del self._store[key]
                    self._misses += 1
                    return None

            # Update access time (for LRU tracking)
            self._store[key] = (response, insert_time, time.time())
            self._hits += 1
            return response

    def set(self, prompt: str, response: str) -> None:
        """
        Store a (prompt, response) pair.

        Evicts the least-recently-used entry if at capacity.

        Args:
            prompt:   Raw prompt string
            response: Generated response string
        """
        key = self._hash(prompt)
        now = time.time()

        with self._lock:
            # Evict LRU if at capacity
            if len(self._store) >= self.max_size and key not in self._store:
                self._evict_lru()

            self._store[key] = (response, now, now)

    def invalidate(self, prompt: str) -> bool:
        """
        Remove a specific prompt from the cache.

        Args:
            prompt: Prompt to invalidate

        Returns:
            True if the entry existed and was removed
        """
        key = self._hash(prompt)
        with self._lock:
            if key in self._store:
                del self._store[key]
                return True
            return False

    def clear(self) -> None:
        """Remove all entries."""
        with self._lock:
            self._store.clear()

    def _evict_lru(self) -> None:
        """Remove the least-recently-used entry."""
        if not self._store:
            return
        # Find the key with the oldest last_access_time
        lru_key = min(self._store, key=lambda k: self._store[k][2])
        del self._store[lru_key]

    @property
    def size(self) -> int:
        """Current number of entries."""
        with self._lock:
            return len(self._store)

    @property
    def hits(self) -> int:
        return self._hits

    @property
    def misses(self) -> int:
        return self._misses

    @property
    def hit_rate(self) -> float:
        total = self._hits + self._misses
        return self._hits / total if total > 0 else 0.0
