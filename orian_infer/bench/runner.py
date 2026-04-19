"""
runner.py — Benchmark orchestrator for Orian Infer.

CLI usage:
    python -m orian_infer.bench --model gpt2 --compare huggingface
    python -m orian_infer.bench --model tinyllama --quantize --n-prompts 10
"""

import argparse
import json
import os
from orian_infer.bench.metrics import measure_generation, BenchmarkMetrics

BENCHMARK_PROMPTS = [
    "The quick brown fox jumps over the lazy dog.",
    "Explain the theory of relativity in simple terms.",
    "Write a short poem about autumn leaves falling.",
    "What is the capital city of Australia?",
    "Describe the process of photosynthesis.",
    "The history of the Roman Empire spans many centuries.",
    "Machine learning models learn patterns from data.",
    "The ocean covers more than 70% of Earth's surface.",
    "In the future, artificial intelligence will transform industries.",
    "Scientists have discovered a new species of deep-sea fish.",
]


def run_benchmark(
    model: str = "gpt2",
    quantize: bool = False,
    speculative: bool = False,
    n_prompts: int = 5,
    max_tokens: int = 50,
    save_path: str | None = None,
) -> BenchmarkMetrics:
    """
    Run a full benchmark of Orian Infer for a given model configuration.

    Args:
        model:      Model name ('gpt2', 'gpt2-medium', 'tinyllama')
        quantize:   Enable INT8 quantization
        speculative: Enable speculative decoding
        n_prompts:  Number of prompts to benchmark
        max_tokens: Max tokens per prompt
        save_path:  If provided, save results as JSON

    Returns:
        BenchmarkMetrics
    """
    from orian_infer import Engine

    print(f"[bench] Loading Engine(model={model}, quantize={quantize}, speculative={speculative})")
    engine = Engine(model=model, quantize=quantize, speculative=speculative)

    prompts = BENCHMARK_PROMPTS[:n_prompts]
    metrics = measure_generation(
        generate_fn=lambda p, t: engine.generate(p, max_tokens=t),
        prompts=prompts,
        max_tokens=max_tokens,
        model_name=model,
        quantized=quantize,
        speculative=speculative,
    )

    metrics.print_summary()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(metrics.to_dict(), f, indent=2)
        print(f"[bench] Results saved to {save_path}")

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Orian Infer benchmark")
    parser.add_argument("--model", default="gpt2", choices=["gpt2", "gpt2-medium", "tinyllama"])
    parser.add_argument("--quantize", action="store_true")
    parser.add_argument("--speculative", action="store_true")
    parser.add_argument("--compare", action="store_true", help="Compare against HuggingFace")
    parser.add_argument("--n-prompts", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=50)
    parser.add_argument("--save", type=str, default=None)
    args = parser.parse_args()

    orian_metrics = run_benchmark(
        model=args.model,
        quantize=args.quantize,
        speculative=args.speculative,
        n_prompts=args.n_prompts,
        max_tokens=args.max_tokens,
        save_path=args.save,
    )

    if args.compare:
        from orian_infer.bench.compare import compare_with_huggingface
        compare_with_huggingface(orian_metrics, args.model, args.n_prompts, args.max_tokens)


if __name__ == "__main__":
    main()
