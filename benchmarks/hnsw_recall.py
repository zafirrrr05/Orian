"""
hnsw_recall.py — HNSW recall@k vs brute-force across dataset sizes.

Usage:
    python benchmarks/hnsw_recall.py
"""

import json
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from orian_serve.cache.hnsw.graph import HNSWGraph

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
DIM = 128
K = 10


def brute_force_knn(query: np.ndarray, data: np.ndarray, k: int) -> list[int]:
    dists = np.linalg.norm(data - query, axis=1)
    return list(np.argsort(dists)[:k])


def recall_at_k(approx: list[int], exact: list[int]) -> float:
    return len(set(approx) & set(exact)) / len(exact)


def main():
    rng = np.random.default_rng(42)
    dataset_sizes = [100, 500, 1000]
    n_queries = 50
    results = []

    print(f"{'N':>6} {'Recall@10':>12} {'HNSW ms':>10} {'BF ms':>10}")
    print("─" * 44)

    for n in dataset_sizes:
        data = rng.standard_normal((n, DIM)).astype(np.float32)
        queries = rng.standard_normal((n_queries, DIM)).astype(np.float32)

        graph = HNSWGraph(dim=DIM, M=16, ef_construction=200)
        for i, vec in enumerate(data):
            graph.insert(vec, node_id=i)

        recalls = []
        hnsw_times = []
        bf_times = []

        for q in queries:
            t0 = time.perf_counter()
            approx_ids = graph.search(q, k=K)
            hnsw_times.append((time.perf_counter() - t0) * 1000)

            t0 = time.perf_counter()
            exact_ids = brute_force_knn(q, data, K)
            bf_times.append((time.perf_counter() - t0) * 1000)

            recalls.append(recall_at_k(approx_ids, exact_ids))

        mean_recall = float(np.mean(recalls))
        mean_hnsw_ms = float(np.mean(hnsw_times))
        mean_bf_ms = float(np.mean(bf_times))

        print(f"{n:>6} {mean_recall:>12.4f} {mean_hnsw_ms:>10.3f} {mean_bf_ms:>10.3f}")

        results.append({
            "n": n,
            "dim": DIM,
            "k": K,
            "recall_at_k": round(mean_recall, 4),
            "hnsw_query_ms": round(mean_hnsw_ms, 3),
            "brute_force_ms": round(mean_bf_ms, 3),
        })

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, "hnsw_recall.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out}")


if __name__ == "__main__":
    main()
