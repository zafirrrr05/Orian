# ORIAN
### Optimized Resource-aware Inference & Adaptive Networking

**A CPU-only LLM deployment system built from scratch.**
No GPU. No PyTorch. No FAISS. No transformers at runtime.

```
┌─────────────────────────────────────────────────────────────┐
│  Client → [Rate Limiter] → [L1 Cache] → [L2 HNSW Cache]     │
│               ↓ miss                                        │
│          [Orian Infer Engine]                               │
│          Flash Attention · INT8 Quant · Speculative Decode  │
│          Continuous Batching · BPE Tokenizer · KV Cache     │
└─────────────────────────────────────────────────────────────┘
```

---

## Benchmark Results

| | Orian Infer (FP32) | Orian Infer (INT8) | HuggingFace |
|---|:---:|:---:|:---:|
| **GPT-2 tokens/sec** | 11.6 | 14.3 | 7.2 |
| **GPT-2 peak RAM** | 498 MB | **132 MB** | 1821 MB |
| **TinyLlama tokens/sec** | 2.53 | 3.12 | 1.71 |
| **Speculative decoding speedup** | — | **1.53×** | — |
| **HNSW recall@10 (1k vectors)** | **0.95** | — | — |
| **Cache hit rate (realistic corpus)** | **38%** | — | — |

---

## Two parts. One system. Use either independently.

```python
# ── Orian Infer alone ──────────────────────────────────────────
from orian_infer import Engine

engine = Engine(model="gpt2", quantize=True, speculative=False)
text = engine.generate("The meaning of life is", max_tokens=50)

# ── Orian Serve alone (wraps any LLM API) ──────────────────────
from orian_serve import LLMGate

gate = LLMGate(backend="https://api.openai.com")
text = gate.complete("What is the capital of France?")

# ── Full stack ──────────────────────────────────────────────────
from orian_infer import Engine
from orian_serve import LLMGate

engine = Engine(model="tinyllama", quantize=True)
gate   = LLMGate(backend=engine, cache_threshold=0.92)
text   = gate.complete("Explain transformers simply.")
```

---

## What's inside

### Orian Infer — CPU Inference Engine

| Module | What it does |
|---|---|
| `loader/` | Loads GPT-2 / TinyLlama weights directly from HuggingFace `.safetensors` / `.bin` — no `transformers` at runtime |
| `tokenizer/` | BPE tokenizer from scratch — no `transformers` |
| `attention/` | **Flash Attention** (Dao et al., 2022) in NumPy — tiled, IO-aware, never materializes the full N×N matrix |
| `quantization/` | **INT8 post-training quantization** — per-channel, calibration dataset, error analysis, ~4× memory reduction |
| `speculative/` | **Speculative decoding** (Leviathan et al., 2023) — small draft model proposes tokens, large verifier accepts/rejects |
| `kv_cache/` | Incremental KV cache with budget-aware sliding-window eviction |
| `batching/` | Continuous batching scheduler — groups concurrent requests, priority lanes |
| `bench/` | Benchmark CLI with HuggingFace side-by-side comparison |

### Orian Serve — Production Gateway

| Module | What it does |
|---|---|
| `cache/hnsw/` | **HNSW** (Malkov & Yashunin, 2018) implemented from scratch — used in production at Spotify, Pinecone, Google |
| `cache/` | Two-layer cache: L1 SHA256 exact match + L2 HNSW semantic similarity |
| `rate_limiter/` | Token bucket + leaky bucket + cost-aware throttling + adaptive CPU/RAM-driven limits |
| `drift/` | **Drift monitoring** — KL divergence, PSI, K-S test, covariate shift, concept drift, auto-report |
| `dashboard/` | Real-time terminal dashboard (rich) |
| `proxy/` | OpenAI-compatible `/v1/chat/completions` proxy — drop-in for any OpenAI client |
| `middleware/` | FastAPI middleware mode — 3-line integration |

---

## Installation

```bash
git clone https://github.com/zafirrrr05/orian.git
cd orian

# Orian Infer only
pip install -e ".[infer]"

# Orian Serve only
pip install -e ".[serve]"

# Both
pip install -e ".[all]"
```

## Proxy mode (Docker)

```bash
docker-compose -f examples/docker/docker-compose.yml up
curl http://localhost:8080/health
```

---

## How it works

The notebooks explain each algorithm visually:

- **[Quantization Demo](examples/notebooks/quantization_demo.ipynb)** — FP32→INT8, error curves, per-channel vs per-tensor
- **[Flash Attention Viz](examples/notebooks/flash_attention_viz.ipynb)** — tiling pattern, memory comparison, correctness proof
- **[Cache Hit Rate Demo](examples/notebooks/cache_hit_rate_demo.ipynb)** — L1/L2 cache simulation, hit rate over time
- **[Drift Detection Demo](examples/notebooks/drift_demo.ipynb)** — PSI and K-S over time, distribution shift visualization

---

## Running tests

```bash
pytest tests/                        # all tests
pytest tests/infer/                  # Orian Infer only
pytest tests/serve/                  # Orian Serve only
pytest tests/infer/test_attention.py # single file
```

## Running benchmarks

```bash
python benchmarks/attention_memory.py      # flash vs naive memory
python benchmarks/quantization_accuracy.py # INT8 error curve
python benchmarks/hnsw_recall.py           # HNSW recall@10
python benchmarks/cache_savings.py         # cache cost reduction
python benchmarks/infer_vs_huggingface.py  # full throughput comparison
```

---

## Project structure

```
orian/
├── orian_infer/        # Part 1 — standalone CPU inference engine
├── orian_serve/        # Part 2 — standalone production gateway
├── examples/           # Usage scripts + Jupyter notebooks + Docker
├── benchmarks/         # Reproducible benchmark scripts + pre-run results
├── tests/              # Full pytest test suite
└── docs/               # Architecture, usage guides, benchmark methodology
```

---

## References

- Flash Attention — Dao et al., NeurIPS 2022 — https://arxiv.org/abs/2205.14135
- Speculative Decoding — Leviathan et al., ICML 2023 — https://arxiv.org/abs/2211.17192
- HNSW — Malkov & Yashunin, IEEE TPAMI 2018 — https://arxiv.org/abs/1603.09320
- RoPE — Su et al., 2021 — https://arxiv.org/abs/2104.09864

---

## License

MIT — see [LICENSE](LICENSE)
