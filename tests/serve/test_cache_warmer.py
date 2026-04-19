"""test_cache_warmer.py — Tests for the cache warmer."""

import pytest
from orian_serve.cache.warmer import CacheWarmer
from orian_serve.cache.exact_cache import ExactCache
from orian_serve.cache.semantic_cache import SemanticCache


class TestCacheWarmer:
    def _make_caches(self):
        return ExactCache(), SemanticCache()

    def _backend(self, prompt: str) -> str:
        return f"response:{prompt}"

    def test_warm_from_list(self):
        warmer = CacheWarmer()
        exact, semantic = self._make_caches()
        prompts = ["hello", "world", "test"]
        count = warmer.warm_from_list(prompts, exact, semantic, self._backend)
        assert count == 3

    def test_warmed_prompts_in_exact_cache(self):
        warmer = CacheWarmer()
        exact, semantic = self._make_caches()
        prompts = ["What is 2+2?"]
        warmer.warm_from_list(prompts, exact, semantic, self._backend)
        assert exact.get("What is 2+2?") == "response:What is 2+2?"

    def test_warm_embeddings_only(self):
        warmer = CacheWarmer()
        _, semantic = self._make_caches()
        prompts = ["hello world", "foo bar"]
        count = warmer.warm_embeddings_only(prompts, semantic)
        assert count == 2
        assert semantic.size == 2

    def test_warm_empty_list(self):
        warmer = CacheWarmer()
        exact, semantic = self._make_caches()
        count = warmer.warm_from_list([], exact, semantic, self._backend)
        assert count == 0

    def test_warm_from_file_missing(self, tmp_path):
        warmer = CacheWarmer()
        exact, semantic = self._make_caches()
        count = warmer.warm_from_file(
            str(tmp_path / "nonexistent.txt"), exact, semantic, self._backend
        )
        assert count == 0

    def test_warm_from_file_reads_prompts(self, tmp_path):
        f = tmp_path / "prompts.txt"
        f.write_text("hello\nworld\ntest\n")
        warmer = CacheWarmer()
        exact, semantic = self._make_caches()
        count = warmer.warm_from_file(str(f), exact, semantic, self._backend)
        assert count == 3
