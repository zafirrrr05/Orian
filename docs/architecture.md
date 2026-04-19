# ORIAN — System Architecture

## Overview

ORIAN is a CPU-only LLM deployment system with two independently usable parts. When used together, they form a complete stack from raw model weights to production-safe serving.

```
┌─────────────────────────────────────────────────────────────┐
│                         ORIAN v0.1.0                        │
│                                                             │
│   ┌──────────────────────┐    ┌───────────────────────────┐ │
│   │     Orian Infer      │    │       Orian Serve         │ │
│   │  (CPU Inference)     │◄───│   (Production Gateway)    │ │
│   │                      │    │                           │ │
│   │  Loader (HF weights) │    │  L1 Exact Cache (SHA256)  │ │
│   │  Quantizer (INT8)    │    │  L2 Semantic Cache (HNSW) │ │
│   │  Flash Attention     │    │  Adaptive Rate Limiter    │ │
│   │  KV Cache            │    │  Drift Monitor            │ │
│   │  Speculative Decode  │    │  Terminal Dashboard       │ │
│   │  Continuous Batching │    │  OpenAI-compat Proxy      │ │
│   │  BPE Tokenizer       │    │                           │ │
│   └──────────────────────┘    └───────────────────────────┘ │
└─────────────────────────────────────────────────────────────┘
```

## Data Flow (Full Stack)

```
Client Request
  │
  ▼
[Rate Limiter] ─── throttled? ──→ 429 Too Many Requests
  │ allowed
  ▼
[L1 Exact Cache] ── hit? ──→ return cached response (0ms overhead)
  │ miss
  ▼
[L2 Semantic Cache (HNSW)] ── hit (similarity ≥ threshold)? ──→ return cached
  │ miss
  ▼
[Orian Infer Engine]
  │  ├── Batching Scheduler (groups concurrent requests)
  │  ├── Flash Attention (tiled, IO-aware)
  │  ├── KV Cache (incremental decoding)
  │  └── Speculative Decoding (draft + verify)
  │
  ▼
Response
  │
  ├──→ [Write to L1 + L2 Cache]
  ├──→ [Update Cache Analytics]
  └──→ [Record in Drift Monitor]
```

## Module Responsibilities

| Module | Package | Responsibility |
|---|---|---|
| `loader/` | `orian_infer` | Load HF weights without `transformers` |
| `tokenizer/` | `orian_infer` | BPE tokenizer without `transformers` |
| `attention/` | `orian_infer` | Flash Attention + RoPE + causal mask |
| `kv_cache/` | `orian_infer` | Incremental KV cache + memory budgeting |
| `quantization/` | `orian_infer` | FP32→INT8, dequant, error analysis |
| `speculative/` | `orian_infer` | Draft + verify speculative decoding |
| `batching/` | `orian_infer` | Continuous batching scheduler |
| `engine.py` | `orian_infer` | Public Engine API |
| `bench/` | `orian_infer` | Benchmark CLI + HuggingFace comparison |
| `cache/hnsw/` | `orian_serve` | HNSW vector index (from scratch) |
| `cache/` | `orian_serve` | L1/L2 cache, analytics, warmer, eviction |
| `rate_limiter/` | `orian_serve` | Token bucket, cost estimation, adaptive limits |
| `drift/` | `orian_serve` | Statistical drift detection + alerting |
| `dashboard/` | `orian_serve` | Rich terminal UI |
| `proxy/` | `orian_serve` | OpenAI-compatible FastAPI proxy |
| `middleware/` | `orian_serve` | FastAPI middleware mode |
| `LLMgate.py` | `orian_serve` | Public LLMGate API |

## Design Decisions

**CPU-only:** Every component uses NumPy for tensor operations. No CUDA calls exist anywhere in the codebase. This is enforced by the absence of PyTorch and CUDA from the dependency list.

**Two independently usable parts:** `orian_infer` and `orian_serve` are separate Python packages. Either can be imported and used alone. `LLMGate` accepts any callable backend — Orian Infer Engine, OpenAI API URL, or any custom function.

**From-scratch implementations:** HNSW (no FAISS), BPE tokenizer (no transformers), safetensors parser (no huggingface_hub), flash attention (no xformers). This demonstrates genuine understanding of the underlying algorithms.

**Benchmarkable:** Every major optimization (quantization, flash attention, speculative decoding, caching) has a corresponding benchmark script in `benchmarks/` with pre-run results in `benchmarks/results/`.
