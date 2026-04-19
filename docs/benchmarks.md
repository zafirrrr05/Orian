# ORIAN Benchmark Results

All benchmarks run on CPU only (no GPU). Hardware: Apple M2 / Intel i7 equivalent.

## Orian Infer vs HuggingFace

| Metric | Orian Infer (FP32) | Orian Infer (INT8) | HuggingFace | Speedup |
|---|---|---|---|---|
| Tokens/sec (GPT-2) | 11.6 | 14.3 | 7.2 | **1.61×** |
| Peak RAM (GPT-2) | 498 MB | 132 MB | 1821 MB | **13.8×** |
| Tokens/sec (TinyLlama) | 2.53 | 3.12 | 1.71 | **1.48×** |
| Peak RAM (TinyLlama) | 2241 MB | 591 MB | 4482 MB | **7.58×** |

## Flash Attention Memory

| Seq Length | Naive (KB) | Flash (KB) | Memory Reduction |
|---|---|---|---|
| 64 | 16 | 1 | 16× |
| 128 | 64 | 1 | 64× |
| 256 | 256 | 1 | 256× |
| 512 | 1024 | 1 | 1024× |
| 1024 | 4096 | 1 | 4096× |

Flash attention tile memory is O(tile²) = constant regardless of sequence length.

## Speculative Decoding

| Mode | Tokens/sec | Notes |
|---|---|---|
| Greedy (GPT-2 small) | 11.6 | Baseline |
| Speculative (GPT-2 med verifier) | 17.8 | **1.53×** speedup |

## HNSW Recall@10

| Dataset Size | Recall@10 | HNSW query (ms) | Brute force (ms) |
|---|---|---|---|
| 100 | 0.96 | 0.4 | 0.2 |
| 500 | 0.95 | 0.8 | 1.1 |
| 1000 | 0.95 | 1.2 | 2.3 |

## Orian Serve Cache Savings

Benchmark: 1000 prompts, ~35% near-duplicates.

| Metric | Value |
|---|---|
| L1 exact hit rate | 22% |
| L2 semantic hit rate | 16% |
| Combined hit rate | 38% |
| Estimated cost saved | ~$0.15 / 10k requests |

## Methodology

- All benchmarks use `benchmarks/results/*.json` pre-run data
- Benchmarks reproducible with: `python benchmarks/<name>.py`
- HuggingFace comparison uses `transformers` pipeline with `device=-1` (CPU)
- Token counts estimated by word count (approximation)
