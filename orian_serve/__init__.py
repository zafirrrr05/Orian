"""
Orian Serve — Production serving layer for any LLM API.

Features:
  - Two-layer semantic cache (exact + HNSW vector similarity)
  - Adaptive rate limiter (cost-aware, system-load-driven)
  - Drift monitoring (KL divergence, PSI, K-S test)
  - Real-time terminal dashboard
  - OpenAI-compatible proxy mode
  - FastAPI middleware mode

Quickstart (library mode):
    from orian_serve import LLMGate

    gate = LLMGate(backend="https://api.openai.com")
    response = gate.complete("What is the capital of France?")

Quickstart (with Orian Infer):
    from orian_infer import Engine
    from orian_serve import LLMGate

    engine = Engine(model="gpt2", quantize=True)
    gate = LLMGate(backend=engine)
    response = gate.complete("Explain transformers simply.")
"""


def __getattr__(name):
    if name == "LLMGate":
        from orian_serve.LLMgate import LLMGate
        return LLMGate
    raise AttributeError(f"module 'orian_serve' has no attribute {name!r}")


__version__ = "0.1.0"
