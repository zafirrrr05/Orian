"""
speculative_speedup.py — Benchmark speculative decoding speedup vs greedy.

Runs the same prompts with and without speculative decoding and compares
tokens/sec and effective speedup.

Usage:
    python benchmarks/speculative_speedup.py
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from orian_infer.bench.runner import run_benchmark, BENCHMARK_PROMPTS

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


def main():
    print("Running greedy baseline...")
    greedy = run_benchmark(
        model="gpt2",
        quantize=False,
        speculative=False,
        n_prompts=5,
        max_tokens=50,
    )

    print("\nRunning with speculative decoding...")
    speculative = run_benchmark(
        model="gpt2-medium",
        quantize=False,
        speculative=True,
        n_prompts=5,
        max_tokens=50,
    )

    speedup = speculative.tokens_per_second / max(greedy.tokens_per_second, 1e-9)
    print(f"\n── Speculative Decoding Speedup ──")
    print(f"  Greedy (gpt2):          {greedy.tokens_per_second:.1f} tok/s")
    print(f"  Speculative (gpt2-med): {speculative.tokens_per_second:.1f} tok/s")
    print(f"  Speedup:                {speedup:.2f}x")

    results = {
        "greedy": greedy.to_dict(),
        "speculative": speculative.to_dict(),
        "speedup": round(speedup, 3),
    }
    out = os.path.join(RESULTS_DIR, "speculative_speedup.json")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {out}")


if __name__ == "__main__":
    main()
