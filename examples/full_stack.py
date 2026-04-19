"""
full_stack.py — Orian Infer + Orian Serve together.

Builds an Engine, wraps it with LLMGate (caching + rate limiting),
and serves 50 prompts while displaying live metrics.

Usage:
    python examples/full_stack.py
    python examples/full_stack.py --model gpt2 --quantize
"""

import argparse
import time
import random
from orian_infer import Engine
from orian_serve import LLMGate

BASE_PROMPTS = [
    "Explain transformers in one sentence.",
    "What is the capital of Japan?",
    "Write a haiku about coding.",
    "How do neural networks learn?",
    "What is backpropagation?",
    "Describe the attention mechanism.",
    "What is a gradient?",
    "How does dropout prevent overfitting?",
    "What is tokenization?",
    "Explain embeddings briefly.",
]

NEAR_DUPS = {
    "Explain transformers in one sentence.": [
        "Briefly explain transformers.",
        "What are transformers in ML?",
    ],
    "What is the capital of Japan?": [
        "Japan's capital city?",
        "Tell me Japan's capital.",
    ],
    "How do neural networks learn?": [
        "How do NNs learn?",
        "Explain neural network training.",
    ],
}


def make_corpus(n: int = 50) -> list[str]:
    rng = random.Random(42)
    corpus = []
    for _ in range(n):
        if rng.random() < 0.4 and NEAR_DUPS:
            base = rng.choice(list(NEAR_DUPS.keys()))
            corpus.append(rng.choice(NEAR_DUPS[base]))
        else:
            corpus.append(rng.choice(BASE_PROMPTS))
    return corpus


def main():
    parser = argparse.ArgumentParser(description="ORIAN full-stack demo")
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--quantize", action="store_true")
    parser.add_argument("--n-prompts", type=int, default=20)
    parser.add_argument("--max-tokens", type=int, default=30)
    args = parser.parse_args()

    print(f"\n{'═'*65}")
    print(f"  ORIAN Full Stack Demo")
    print(f"  Engine: {args.model} | Quantize: {args.quantize}")
    print(f"{'═'*65}\n")

    print("[1/3] Loading Orian Infer engine...")
    engine = Engine(model=args.model, quantize=args.quantize)

    print("[2/3] Setting up Orian Serve gateway...")
    gate = LLMGate(
        backend=engine,
        cache_threshold=0.5,
        start_system_monitor=False,
        drift_monitoring=True,
    )

    print(f"[3/3] Serving {args.n_prompts} prompts...\n")
    corpus = make_corpus(args.n_prompts)

    t_start = time.perf_counter()
    for i, prompt in enumerate(corpus):
        t0 = time.perf_counter()
        response = gate.complete(prompt, max_tokens=args.max_tokens)
        ms = (time.perf_counter() - t0) * 1000
        print(f"  [{i+1:2d}] {ms:6.1f}ms | {prompt[:40]!r}")

    total = time.perf_counter() - t_start
    m = gate.metrics()
    cache = m["cache"]["combined"]

    print(f"\n{'─'*65}")
    print(f"  ORIAN Summary — {args.n_prompts} requests in {total:.1f}s")
    print(f"  Throughput:      {args.n_prompts / total:.1f} req/s")
    print(f"  L1 hit rate:     {m['cache']['l1']['hit_rate']:.1%}")
    print(f"  L2 hit rate:     {m['cache']['l2']['hit_rate']:.1%}")
    print(f"  Overall hit rate:{cache['overall_hit_rate']:.1%}")
    print(f"  Drift status:    {m['drift_status']}")
    print(f"{'═'*65}\n")

    gate.stop()


if __name__ == "__main__":
    main()
