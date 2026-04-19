"""
infer_only.py — Orian Infer standalone example.

Demonstrates loading the Engine, running generation, and measuring tokens/sec.

Usage:
    python examples/infer_only.py
    python examples/infer_only.py --model gpt2 --quantize
"""

import argparse
import time
from orian_infer import Engine

PROMPTS = [
    "The future of artificial intelligence is",
    "Once upon a time in a land far away,",
    "The most important thing in software engineering is",
    "Quantum computing will revolutionize",
    "The key to understanding transformers is",
]


def main():
    parser = argparse.ArgumentParser(description="Orian Infer standalone demo")
    parser.add_argument("--model", default="gpt2", choices=["gpt2", "gpt2-medium", "tinyllama"])
    parser.add_argument("--quantize", action="store_true", help="Use INT8 quantization")
    parser.add_argument("--max-tokens", type=int, default=50)
    args = parser.parse_args()

    print(f"\n{'─'*60}")
    print(f"  Orian Infer  |  model={args.model}  |  quantize={args.quantize}")
    print(f"{'─'*60}\n")

    engine = Engine(
        model=args.model,
        quantize=args.quantize,
        speculative=False,
    )

    total_tokens = 0
    t_start = time.perf_counter()

    for i, prompt in enumerate(PROMPTS):
        print(f"[{i+1}/{len(PROMPTS)}] Prompt: {prompt!r}")
        t0 = time.perf_counter()
        output = engine.generate(prompt, max_tokens=args.max_tokens)
        elapsed = time.perf_counter() - t0
        n_words = len(output.split())
        total_tokens += n_words
        print(f"  → {output}")
        print(f"  ≈ {n_words} tokens in {elapsed:.2f}s ({n_words/elapsed:.1f} tok/s)\n")

    total_elapsed = time.perf_counter() - t_start
    print(f"{'─'*60}")
    print(f"  Total: {total_tokens} tokens in {total_elapsed:.2f}s")
    print(f"  Throughput: {total_tokens/total_elapsed:.1f} tok/s")
    print(f"{'─'*60}\n")


if __name__ == "__main__":
    main()
