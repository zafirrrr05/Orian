"""
metrics.py — Benchmark metrics collection for Orian Infer.

Measures:
  - Tokens per second (throughput)
  - Peak RAM usage (via tracemalloc)
  - Per-token latency: p50, p95, p99
"""

import time
import tracemalloc
import numpy as np
from dataclasses import dataclass, field


@dataclass
class BenchmarkMetrics:
    """Results from a single benchmark run."""
    model_name: str
    n_prompts: int
    total_tokens_generated: int
    total_time_seconds: float
    tokens_per_second: float
    peak_ram_mb: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    quantized: bool = False
    speculative: bool = False
    per_token_latencies_ms: list[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "model": self.model_name,
            "n_prompts": self.n_prompts,
            "total_tokens": self.total_tokens_generated,
            "total_time_s": round(self.total_time_seconds, 3),
            "tokens_per_second": round(self.tokens_per_second, 2),
            "peak_ram_mb": round(self.peak_ram_mb, 1),
            "latency_p50_ms": round(self.latency_p50_ms, 2),
            "latency_p95_ms": round(self.latency_p95_ms, 2),
            "latency_p99_ms": round(self.latency_p99_ms, 2),
            "quantized": self.quantized,
            "speculative": self.speculative,
        }

    def print_summary(self) -> None:
        q_tag = " [INT8]" if self.quantized else ""
        s_tag = " [speculative]" if self.speculative else ""
        print(f"\n── Orian Infer Benchmark: {self.model_name}{q_tag}{s_tag} ──")
        print(f"  Prompts:          {self.n_prompts}")
        print(f"  Tokens generated: {self.total_tokens_generated}")
        print(f"  Total time:       {self.total_time_seconds:.2f}s")
        print(f"  Throughput:       {self.tokens_per_second:.1f} tok/s")
        print(f"  Peak RAM:         {self.peak_ram_mb:.1f} MB")
        print(f"  Latency p50:      {self.latency_p50_ms:.1f} ms/tok")
        print(f"  Latency p95:      {self.latency_p95_ms:.1f} ms/tok")
        print(f"  Latency p99:      {self.latency_p99_ms:.1f} ms/tok")


def measure_generation(
    generate_fn: "Callable[[str, int], str]",
    prompts: list[str],
    max_tokens: int = 50,
    model_name: str = "unknown",
    quantized: bool = False,
    speculative: bool = False,
) -> BenchmarkMetrics:
    """
    Measure throughput and latency for a generation function.

    Args:
        generate_fn:  Function(prompt, max_tokens) → str
        prompts:      List of input prompts
        max_tokens:   Max tokens per prompt
        model_name:   Label for reporting
        quantized:    Whether INT8 quantization is active
        speculative:  Whether speculative decoding is active

    Returns:
        BenchmarkMetrics
    """
    per_token_latencies: list[float] = []
    total_tokens = 0

    tracemalloc.start()
    t_start = time.perf_counter()

    for prompt in prompts:
        t0 = time.perf_counter()
        output = generate_fn(prompt, max_tokens)
        t1 = time.perf_counter()

        n_tokens = max(1, len(output.split()))  # approximate token count
        elapsed_ms = (t1 - t0) * 1000
        ms_per_token = elapsed_ms / n_tokens
        per_token_latencies.extend([ms_per_token] * n_tokens)
        total_tokens += n_tokens

    total_time = time.perf_counter() - t_start
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    lats = np.array(per_token_latencies)
    return BenchmarkMetrics(
        model_name=model_name,
        n_prompts=len(prompts),
        total_tokens_generated=total_tokens,
        total_time_seconds=total_time,
        tokens_per_second=total_tokens / max(total_time, 1e-9),
        peak_ram_mb=peak_bytes / 1024 / 1024,
        latency_p50_ms=float(np.percentile(lats, 50)) if len(lats) > 0 else 0.0,
        latency_p95_ms=float(np.percentile(lats, 95)) if len(lats) > 0 else 0.0,
        latency_p99_ms=float(np.percentile(lats, 99)) if len(lats) > 0 else 0.0,
        quantized=quantized,
        speculative=speculative,
        per_token_latencies_ms=per_token_latencies,
    )
