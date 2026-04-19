"""
infer_vs_huggingface.py — Benchmark Orian Infer vs HuggingFace baseline.

Runs both models on the same prompts and saves results to results/.

Usage:
    python benchmarks/infer_vs_huggingface.py
    python benchmarks/infer_vs_huggingface.py --model gpt2 --quantize
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from orian_infer.bench.runner import run_benchmark, BENCHMARK_PROMPTS
from orian_infer.bench.compare import compare_with_huggingface

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gpt2", choices=["gpt2", "gpt2-medium", "tinyllama"])
    parser.add_argument("--quantize", action="store_true")
    parser.add_argument("--n-prompts", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=50)
    args = parser.parse_args()

    save_name = f"{args.model}_bench"
    if args.quantize:
        save_name += "_int8"
    save_path = os.path.join(RESULTS_DIR, f"{save_name}.json")

    orian_metrics = run_benchmark(
        model=args.model,
        quantize=args.quantize,
        n_prompts=args.n_prompts,
        max_tokens=args.max_tokens,
        save_path=save_path,
    )

    compare_with_huggingface(orian_metrics, args.model, args.n_prompts, args.max_tokens)


if __name__ == "__main__":
    main()
