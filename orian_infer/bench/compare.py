"""
compare.py — Compare Orian Infer against HuggingFace baseline.

Runs the same prompts through HuggingFace's pipeline and computes
a side-by-side comparison table of tokens/sec, RAM, and latency.

HuggingFace is only needed for comparison — it is NOT a runtime
dependency of Orian Infer itself.
"""

import time
import tracemalloc
import numpy as np
from orian_infer.bench.metrics import BenchmarkMetrics
from orian_infer.bench.runner import BENCHMARK_PROMPTS


def compare_with_huggingface(
    orian_metrics: BenchmarkMetrics,
    model_name: str,
    n_prompts: int = 5,
    max_tokens: int = 50,
) -> None:
    """
    Run HuggingFace baseline and print a comparison table.

    Args:
        orian_metrics: Pre-computed Orian Infer metrics
        model_name:    HuggingFace model name
        n_prompts:     Number of prompts to run
        max_tokens:    Max tokens per prompt
    """
    try:
        hf_metrics = _run_huggingface(model_name, n_prompts, max_tokens)
        _print_comparison(orian_metrics, hf_metrics)
    except ImportError:
        print(
            "\n[compare] HuggingFace transformers not installed. "
            "Install with: pip install transformers torch\n"
            "Showing Orian Infer results only."
        )
        orian_metrics.print_summary()


def _run_huggingface(
    model_name: str,
    n_prompts: int,
    max_tokens: int,
) -> BenchmarkMetrics:
    """Run HuggingFace pipeline and collect metrics."""
    import transformers  # type: ignore

    hf_name_map = {
        "gpt2": "gpt2",
        "gpt2-medium": "gpt2-medium",
        "tinyllama": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    }
    hf_name = hf_name_map.get(model_name, model_name)

    print(f"[compare] Loading HuggingFace pipeline for '{hf_name}'...")
    pipe = transformers.pipeline(
        "text-generation",
        model=hf_name,
        device=-1,  # CPU only
        torch_dtype="auto",
    )

    prompts = BENCHMARK_PROMPTS[:n_prompts]
    per_token_latencies: list[float] = []
    total_tokens = 0

    tracemalloc.start()
    t_start = time.perf_counter()

    for prompt in prompts:
        t0 = time.perf_counter()
        output = pipe(prompt, max_new_tokens=max_tokens, do_sample=False)
        t1 = time.perf_counter()

        generated_text = output[0]["generated_text"][len(prompt):]
        n_tokens = max(1, len(generated_text.split()))
        elapsed_ms = (t1 - t0) * 1000
        ms_per_token = elapsed_ms / n_tokens
        per_token_latencies.extend([ms_per_token] * n_tokens)
        total_tokens += n_tokens

    total_time = time.perf_counter() - t_start
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    lats = np.array(per_token_latencies)
    return BenchmarkMetrics(
        model_name=f"{model_name} (HuggingFace)",
        n_prompts=n_prompts,
        total_tokens_generated=total_tokens,
        total_time_seconds=total_time,
        tokens_per_second=total_tokens / max(total_time, 1e-9),
        peak_ram_mb=peak_bytes / 1024 / 1024,
        latency_p50_ms=float(np.percentile(lats, 50)) if len(lats) > 0 else 0.0,
        latency_p95_ms=float(np.percentile(lats, 95)) if len(lats) > 0 else 0.0,
        latency_p99_ms=float(np.percentile(lats, 99)) if len(lats) > 0 else 0.0,
    )


def _print_comparison(orian: BenchmarkMetrics, hf: BenchmarkMetrics) -> None:
    """Print a side-by-side comparison table."""
    speedup = orian.tokens_per_second / max(hf.tokens_per_second, 1e-9)
    ram_reduction = hf.peak_ram_mb / max(orian.peak_ram_mb, 1e-9)

    print("\n" + "═" * 70)
    print("  ORIAN Infer vs HuggingFace Comparison")
    print("═" * 70)
    print(f"  {'Metric':<30} {'Orian Infer':>15} {'HuggingFace':>15}")
    print("─" * 70)
    print(f"  {'Tokens/sec':.<30} {orian.tokens_per_second:>14.1f} {hf.tokens_per_second:>14.1f}")
    print(f"  {'Peak RAM (MB)':.<30} {orian.peak_ram_mb:>14.1f} {hf.peak_ram_mb:>14.1f}")
    print(f"  {'Latency p50 (ms/tok)':.<30} {orian.latency_p50_ms:>14.1f} {hf.latency_p50_ms:>14.1f}")
    print(f"  {'Latency p95 (ms/tok)':.<30} {orian.latency_p95_ms:>14.1f} {hf.latency_p95_ms:>14.1f}")
    print("═" * 70)
    print(f"  Speedup:        {speedup:.2f}x faster")
    print(f"  RAM reduction:  {ram_reduction:.2f}x less memory")
    print("═" * 70 + "\n")
