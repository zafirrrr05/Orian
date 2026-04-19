"""
attention_memory.py — Flash attention memory vs naive attention across sequence lengths.

Usage:
    python benchmarks/attention_memory.py
"""

import json
import os
import sys
import time
import tracemalloc
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from orian_infer.attention.flash_attention import flash_attention, naive_attention

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
SEQ_LENGTHS = [64, 128, 256, 512, 1024]
BATCH, HEADS, HEAD_DIM, TILE = 1, 8, 64, 64


def measure_attention(fn, q, k, v, **kwargs):
    tracemalloc.start()
    t0 = time.perf_counter()
    out = fn(q, k, v, **kwargs)
    elapsed = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return elapsed * 1000, peak / 1024


def main():
    results = []
    rng = np.random.default_rng(0)

    for seq_len in SEQ_LENGTHS:
        q = rng.standard_normal((BATCH, HEADS, seq_len, HEAD_DIM)).astype(np.float32)
        k = rng.standard_normal((BATCH, HEADS, seq_len, HEAD_DIM)).astype(np.float32)
        v = rng.standard_normal((BATCH, HEADS, seq_len, HEAD_DIM)).astype(np.float32)

        naive_ms, naive_kb = measure_attention(naive_attention, q, k, v)
        flash_ms, flash_kb = measure_attention(flash_attention, q, k, v, tile_size=TILE)

        speedup = naive_ms / max(flash_ms, 1e-9)
        mem_reduction = naive_kb / max(flash_kb, 1e-9)

        print(
            f"seq={seq_len:4d} | naive: {naive_ms:7.1f}ms {naive_kb:8.1f}KB | "
            f"flash: {flash_ms:7.1f}ms {flash_kb:8.1f}KB | "
            f"speedup: {speedup:.2f}x | mem: {mem_reduction:.2f}x"
        )

        results.append({
            "seq_len": seq_len,
            "naive_ms": round(naive_ms, 2),
            "naive_kb": round(naive_kb, 1),
            "flash_ms": round(flash_ms, 2),
            "flash_kb": round(flash_kb, 1),
            "speedup": round(speedup, 3),
            "memory_reduction": round(mem_reduction, 3),
        })

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, "attention_memory.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out}")


if __name__ == "__main__":
    main()
