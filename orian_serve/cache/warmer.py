"""
warmer.py — Pre-populates the cache from a seed prompt corpus.

Cache warming ensures the cache is populated before serving live traffic,
preventing cold-start latency spikes on the first requests.

Seed prompts can be loaded from:
  - A plain text file (one prompt per line)
  - A list of strings passed directly
"""

import os
import time
from orian_serve.cache.exact_cache import ExactCache
from orian_serve.cache.semantic_cache import SemanticCache


class CacheWarmer:
    """
    Warms the exact and semantic caches from a seed prompt corpus.

    Usage:
        warmer = CacheWarmer()
        warmer.warm_from_file(
            path="seed_prompts.txt",
            exact_cache=exact_cache,
            semantic_cache=semantic_cache,
            backend_fn=lambda p: engine.generate(p),
        )
    """

    def warm_from_file(
        self,
        path: str,
        exact_cache: ExactCache,
        semantic_cache: SemanticCache,
        backend_fn: "Callable[[str], str]",
        max_prompts: int = 500,
    ) -> int:
        """
        Load prompts from a file and warm the caches.

        Args:
            path:          Path to text file with one prompt per line
            exact_cache:   ExactCache instance to warm
            semantic_cache: SemanticCache instance to warm
            backend_fn:    Function(prompt) → response (calls the LLM)
            max_prompts:   Maximum prompts to process

        Returns:
            Number of prompts warmed
        """
        if not os.path.exists(path):
            print(f"[warmer] Seed file not found: {path}")
            return 0

        with open(path, "r", encoding="utf-8") as f:
            prompts = [line.strip() for line in f if line.strip()]

        return self.warm_from_list(
            prompts=prompts[:max_prompts],
            exact_cache=exact_cache,
            semantic_cache=semantic_cache,
            backend_fn=backend_fn,
        )

    def warm_from_list(
        self,
        prompts: list[str],
        exact_cache: ExactCache,
        semantic_cache: SemanticCache,
        backend_fn: "Callable[[str], str]",
    ) -> int:
        """
        Warm caches from a list of prompts.

        Args:
            prompts:       List of seed prompt strings
            exact_cache:   ExactCache to warm
            semantic_cache: SemanticCache to warm
            backend_fn:    Function(prompt) → response

        Returns:
            Number of prompts successfully warmed
        """
        count = 0
        t_start = time.time()

        for prompt in prompts:
            try:
                response = backend_fn(prompt)
                exact_cache.set(prompt, response)
                semantic_cache.set(prompt, response)
                count += 1
            except Exception as e:
                print(f"[warmer] Warning: failed to warm '{prompt[:50]}': {e}")
                continue

        elapsed = time.time() - t_start
        print(
            f"[warmer] Warmed {count}/{len(prompts)} prompts "
            f"in {elapsed:.1f}s ({count/max(elapsed, 0.001):.1f} prompts/s)"
        )
        return count

    def warm_embeddings_only(
        self,
        prompts: list[str],
        semantic_cache: SemanticCache,
        responses: list[str] | None = None,
    ) -> int:
        """
        Pre-insert prompt embeddings into the semantic cache without calling the LLM.

        Useful when responses are already known (e.g., from a FAQ dataset).

        Args:
            prompts:        Prompts to embed and insert
            semantic_cache: SemanticCache to populate
            responses:      Pre-computed responses (None → use placeholder)

        Returns:
            Number of entries inserted
        """
        count = 0
        for i, prompt in enumerate(prompts):
            resp = responses[i] if responses and i < len(responses) else f"[warm:{i}]"
            try:
                semantic_cache.set(prompt, resp)
                count += 1
            except Exception:
                continue
        print(f"[warmer] Pre-embedded {count} prompts into semantic cache.")
        return count
