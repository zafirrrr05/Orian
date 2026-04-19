"""
eviction.py — TTL and LRU eviction policies for cache management.

Provides the EvictionPolicy class used by both ExactCache and SemanticCache
to manage entry lifetimes and enforce size limits.
"""

import time
import threading
from collections import OrderedDict


class LRUCache:
    """
    Generic LRU cache with optional TTL expiry.

    Uses an OrderedDict to maintain insertion/access order.
    O(1) get and set operations.

    Usage:
        lru = LRUCache(max_size=1000, ttl_seconds=600)
        lru.set("key", "value")
        val = lru.get("key")  # returns "value" or None if expired/missing
    """

    def __init__(
        self,
        max_size: int = 1000,
        ttl_seconds: float | None = None,
    ) -> None:
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self._cache: OrderedDict[str, tuple[object, float]] = OrderedDict()
        self._lock = threading.RLock()

    def get(self, key: str) -> object | None:
        """
        Retrieve a value, updating its recency.

        Returns None if key is missing or expired.
        """
        with self._lock:
            if key not in self._cache:
                return None

            value, insert_time = self._cache[key]

            if self.ttl_seconds is not None:
                if time.time() - insert_time > self.ttl_seconds:
                    del self._cache[key]
                    return None

            # Move to end (most recently used)
            self._cache.move_to_end(key)
            return value

    def set(self, key: str, value: object) -> None:
        """Insert or update a key-value pair."""
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                self._cache[key] = (value, time.time())
            else:
                if len(self._cache) >= self.max_size:
                    # Evict least recently used (first item)
                    self._cache.popitem(last=False)
                self._cache[key] = (value, time.time())

    def delete(self, key: str) -> bool:
        """Remove a key. Returns True if it existed."""
        with self._lock:
            if key in self._cache:
                del self._cache[key]
                return True
            return False

    def clear(self) -> None:
        """Remove all entries."""
        with self._lock:
            self._cache.clear()

    def evict_expired(self) -> int:
        """Scan and remove all expired entries. Returns count removed."""
        if self.ttl_seconds is None:
            return 0
        now = time.time()
        expired = []
        with self._lock:
            for key, (_, insert_time) in list(self._cache.items()):
                if now - insert_time > self.ttl_seconds:
                    expired.append(key)
            for key in expired:
                del self._cache[key]
        return len(expired)

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._cache)

    @property
    def keys(self) -> list[str]:
        with self._lock:
            return list(self._cache.keys())
