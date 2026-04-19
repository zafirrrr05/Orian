"""
semantic_cache.py — L2 semantic similarity cache using HNSW.

Catches near-duplicate prompts that are worded differently:
  "What is the capital of France?" ≈ "France capital city?"

When a prompt's embedding is within cosine similarity threshold of a cached
embedding, the cached response is returned without calling the LLM.

This is the key technique for reducing LLM API costs in production.
"""

import threading
import time
from orian_serve.cache.hnsw.graph import HNSWGraph
from orian_serve.cache.embedder import Embedder


class SemanticCache:
    """
    HNSW-backed semantic similarity cache.

    For each new prompt:
      1. Embed the prompt to a vector
      2. Search HNSW for the nearest cached vector
      3. If cosine similarity ≥ threshold, return the cached response
      4. Otherwise, call the backend and insert into the cache

    Usage:
        cache = SemanticCache(threshold=0.92)
        hit = cache.get("France capital?")          # None on first call
        cache.set("France capital?", "Paris")
        hit = cache.get("What is France's capital?") # "Paris" (semantic hit)
    """

    def __init__(
        self,
        threshold: float = 0.92,
        max_size: int = 5000,
        ttl_seconds: float | None = 3600.0,
        dim: int = 128,
        M: int = 16,
        ef_construction: int = 200,
        ef_search: int = 50,
    ) -> None:
        """
        Args:
            threshold:      Minimum cosine similarity to count as a cache hit
            max_size:       Maximum number of vectors in the index
            ttl_seconds:    Entry lifetime (None = no expiry)
            dim:            Embedding dimension
            M:              HNSW M parameter (connections per node)
            ef_construction: HNSW build-time exploration factor
            ef_search:      HNSW query-time exploration factor
        """
        self.threshold = threshold
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds

        self._embedder = Embedder(dim=dim)
        self._graph = HNSWGraph(
            dim=dim, M=M,
            ef_construction=ef_construction,
            ef_search=ef_search,
        )

        # node_id → (prompt, response, insert_time)
        self._entries: dict[int, tuple[str, str, float]] = {}
        self._next_id: int = 0
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0

    def get(self, prompt: str) -> str | None:
        """
        Look up a semantically similar prompt.

        Args:
            prompt: Input prompt string

        Returns:
            Cached response if similarity ≥ threshold, else None
        """
        with self._lock:
            if self._next_id == 0:
                self._misses += 1
                return None

            vec = self._embedder.embed(prompt)
            results = self._graph.search_with_scores(vec, k=1)

            if not results:
                self._misses += 1
                return None

            similarity, node_id = results[0]

            if similarity < self.threshold:
                self._misses += 1
                return None

            entry = self._entries.get(node_id)
            if entry is None:
                self._misses += 1
                return None

            _, response, insert_time = entry

            # TTL check
            if self.ttl_seconds is not None:
                if time.time() - insert_time > self.ttl_seconds:
                    self._misses += 1
                    return None

            self._hits += 1
            return response

    def set(self, prompt: str, response: str) -> None:
        """
        Insert a (prompt, response) pair into the semantic cache.

        Args:
            prompt:   Input prompt
            response: LLM response to cache
        """
        with self._lock:
            if self._next_id >= self.max_size:
                return  # At capacity — do not insert

            vec = self._embedder.embed(prompt)
            node_id = self._next_id
            self._next_id += 1

            self._graph.insert(vec, node_id=node_id)
            self._entries[node_id] = (prompt, response, time.time())

    def clear(self) -> None:
        """Clear the entire semantic cache."""
        with self._lock:
            self._graph = HNSWGraph(
                dim=self._embedder.dim,
                M=self._graph.M,
                ef_construction=self._graph.ef_construction,
                ef_search=self._graph.ef_search,
            )
            self._entries.clear()
            self._next_id = 0

    @property
    def size(self) -> int:
        with self._lock:
            return self._next_id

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
