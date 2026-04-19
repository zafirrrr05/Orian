"""
serve_only.py — Orian Serve standalone example.

Wraps any OpenAI-compatible API (or a mock backend) with semantic caching,
rate limiting, and drift monitoring. Demonstrates cache hit rates.

Usage:
    python examples/serve_only.py
    python examples/serve_only.py --backend https://api.openai.com
"""

import argparse
import time
from orian_serve import LLMGate


class MockBackend:
    """Simulates an LLM API call with a fixed latency."""

    def __init__(self, latency_ms: float = 100.0):
        self._latency = latency_ms / 1000.0
        self.call_count = 0

    def generate(self, prompt: str, max_tokens: int = 100) -> str:
        time.sleep(self._latency)
        self.call_count += 1
        return f"[Response to: {prompt[:40]}...]"


# 10 prompts — 4 near-duplicates, 6 unique
PROMPTS = [
    "What is the capital of France?",
    "Explain machine learning in simple terms.",
    "What is the capital city of France?",        # near-dup of #1
    "Write a short poem about the ocean.",
    "Explain ML briefly.",                         # near-dup of #2
    "How does photosynthesis work?",
    "Tell me France's capital.",                   # near-dup of #1
    "What are neural networks?",
    "Describe machine learning simply.",           # near-dup of #2
    "What is the boiling point of water?",
]


def main():
    parser = argparse.ArgumentParser(description="Orian Serve standalone demo")
    parser.add_argument("--backend", default=None, help="Upstream API URL (None = mock)")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    print(f"\n{'─'*60}")
    print(f"  Orian Serve  |  threshold={args.threshold}")
    print(f"{'─'*60}\n")

    if args.backend:
        backend = args.backend
    else:
        backend = MockBackend(latency_ms=80)

    gate = LLMGate(
        backend=backend,
        cache_threshold=args.threshold,
        start_system_monitor=False,
        drift_monitoring=False,
    )

    for i, prompt in enumerate(PROMPTS):
        t0 = time.perf_counter()
        try:
            response = gate.complete(prompt, max_tokens=50)
            elapsed_ms = (time.perf_counter() - t0) * 1000
            print(f"[{i+1:2d}] {prompt[:45]!r:<47} → {elapsed_ms:6.1f}ms")
        except RuntimeError as e:
            print(f"[{i+1:2d}] THROTTLED: {e}")

    m = gate.metrics()
    cache = m["cache"]["combined"]

    print(f"\n{'─'*60}")
    print(f"  Results after {len(PROMPTS)} requests:")
    print(f"  L1 hit rate:     {m['cache']['l1']['hit_rate']:.1%}")
    print(f"  L2 hit rate:     {m['cache']['l2']['hit_rate']:.1%}")
    print(f"  Overall hit rate:{cache['overall_hit_rate']:.1%}")
    print(f"  Latency saved:   {cache['total_latency_saved_ms']:.0f}ms")
    if hasattr(backend, "call_count"):
        saved = len(PROMPTS) - backend.call_count
        print(f"  Backend calls:   {backend.call_count}/{len(PROMPTS)} ({saved} saved)")
    print(f"{'─'*60}\n")

    gate.stop()


if __name__ == "__main__":
    main()
