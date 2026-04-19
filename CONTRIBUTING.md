# Contributing to ORIAN

Thank you for your interest in contributing to ORIAN!

## Getting Started

```bash
git clone https://github.com/your-username/orian.git
cd orian
pip install -e ".[all]"
pytest tests/
```

## Project Structure

- `orian_infer/` — CPU inference engine (standalone, no GPU required)
- `orian_serve/` — Production serving layer (standalone, wraps any LLM API)
- `tests/` — Full test suite (pytest)
- `benchmarks/` — Reproducible benchmark scripts
- `examples/` — Usage examples and Jupyter notebooks
- `docs/` — Documentation

## Development Guidelines

1. **No GPU dependencies.** ORIAN is CPU-only by design. Do not introduce CUDA, PyTorch, or transformers as runtime dependencies.
2. **Test everything.** Every new module must have a corresponding test in `tests/`.
3. **Benchmark new optimizations.** If you claim a speedup, prove it with a benchmark script.
4. **Imports must be used.** Never import a package that is not used in the file.
5. **Follow existing patterns.** Each module has a clear single responsibility — keep it that way.

## Allowed Runtime Dependencies

### orian_infer
- `numpy` — tensor ops
- `matplotlib` — visualizations
- `requests` — downloading weights

### orian_serve
- `numpy` — vector math
- `fastapi` — proxy server
- `uvicorn` — ASGI server
- `rich` — terminal dashboard
- `psutil` — system metrics
- `httpx` — async HTTP client

## Running Tests

```bash
# All tests
pytest tests/

# Infer only
pytest tests/infer/

# Serve only
pytest tests/serve/

# Single file
pytest tests/infer/test_attention.py -v
```

## Submitting a PR

1. Fork the repo and create a branch: `git checkout -b feature/my-feature`
2. Make your changes
3. Run `pytest tests/` — all tests must pass
4. Open a pull request with a clear description of what you changed and why
