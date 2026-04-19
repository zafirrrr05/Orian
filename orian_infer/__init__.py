"""
Orian Infer — CPU-only inference engine for transformer models.

Supports GPT-2 (small, medium) and TinyLlama (1.1B).
No PyTorch. No CUDA. No transformers runtime dependency.

Quickstart:
    from orian_infer import Engine

    engine = Engine(model="gpt2", quantize=True, speculative=False)
    response = engine.generate("The meaning of life is", max_tokens=50)
    print(response)
"""

from orian_infer.engine import Engine

__all__ = ["Engine"]
__version__ = "0.1.0"
