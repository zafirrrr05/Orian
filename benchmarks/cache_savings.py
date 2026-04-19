"""
cache_savings.py — Simulate cache savings on a realistic prompt corpus.

Simulates 1000 prompts with ~35% near-duplicates and measures:
  - L1 exact cache hit rate
  - L2 semantic cache hit rate
  - Estimated API cost reduction

Usage:
    python benchmarks/cache_savings.py
"""

import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")

BASE_PROMPTS = [
    "What is the capital of France?",
    "Explain machine learning in simple terms.",
    "Write a haiku about winter.",
    "What causes climate change?",
    "How does a computer work?",
    "What is the speed of light?",
    "Describe the water cycle.",
    "What is photosynthesis?",
    "How do vaccines work?",
    "What is the theory of evolution?",
]

NEAR_DUPLICATES = {
    "What is the capital of France?": [
        "What's the capital city of France?",
        "Tell me the capital of France.",
        "France capital city?",
    ],
    "Explain machine learning in simple terms.": [
        "Explain ML simply.",
        "What is machine learning? Keep it simple.",
        "Describe machine learning briefly.",
    ],
}


def simulate_corpus(n: int = 1000, duplicate_rate: float = 0.35) -> list[str]:
    rng = np.random.default_rng(0)
    corpus = []
    for _ in range(n):
        if rng.random() < duplicate_rate:
            base = rng.choice(list(NEAR_DUPLICATES.keys()))
            variants = NEAR_DUPLICATES[base]
            corpus.append(rng.choice(variants))
        else:
            corpus.append(rng.choice(BASE_PROMPTS))
    return corpus


def main():
    corpus = simulate_corpus(n=1000)
    exact_hits = 0
    semantic_hits = 0
    exact_cache: dict[str, str] = {}
    cost_per_1k_tokens = 0.002
    avg_tokens_per_prompt = 15

    for prompt in corpus:
        if prompt in exact_cache:
            exact_hits += 1
            continue

        matched = False
        for cached_prompt in list(exact_cache.keys())[:50]:
            similarity = _simple_similarity(prompt, cached_prompt)
            if similarity > 0.8:
                semantic_hits += 1
                matched = True
                break

        if not matched:
            exact_cache[prompt] = f"[response to: {prompt}]"

    total = len(corpus)
    total_hits = exact_hits + semantic_hits
    hit_rate = total_hits / total
    tokens_saved = total_hits * avg_tokens_per_prompt
    cost_saved = (tokens_saved / 1000) * cost_per_1k_tokens

    print(f"\n── Cache Savings Simulation (n={total}) ──")
    print(f"  Exact cache hits:    {exact_hits:>5} ({exact_hits/total:.1%})")
    print(f"  Semantic cache hits: {semantic_hits:>5} ({semantic_hits/total:.1%})")
    print(f"  Total hit rate:      {hit_rate:.1%}")
    print(f"  Tokens saved:        {tokens_saved:,}")
    print(f"  Estimated cost saved: ${cost_saved:.4f} (@ ${cost_per_1k_tokens}/1k tokens)")

    results = {
        "n_prompts": total,
        "exact_hits": exact_hits,
        "semantic_hits": semantic_hits,
        "total_hits": total_hits,
        "hit_rate": round(hit_rate, 4),
        "tokens_saved": tokens_saved,
        "estimated_cost_saved_usd": round(cost_saved, 6),
    }

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, "cache_savings.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Results saved to {out}")


def _simple_similarity(a: str, b: str) -> float:
    words_a = set(a.lower().split())
    words_b = set(b.lower().split())
    if not words_a or not words_b:
        return 0.0
    return len(words_a & words_b) / len(words_a | words_b)


if __name__ == "__main__":
    main()
