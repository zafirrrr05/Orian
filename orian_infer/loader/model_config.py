"""
model_config.py — Parses HuggingFace config.json into a typed ModelConfig dataclass.

Supports GPT-2 and TinyLlama config formats. Both use different key names
for some fields — this module normalizes them into a single interface.
"""

import json
from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    """
    Normalized model configuration for GPT-2 and TinyLlama.

    All fields have sensible defaults matching GPT-2 small.
    """

    # Architecture
    model_type: str = "gpt2"          # 'gpt2' or 'llama'
    vocab_size: int = 50257
    n_layers: int = 12                # num_hidden_layers
    n_heads: int = 12                 # num_attention_heads
    n_kv_heads: int = 12             # for GQA (TinyLlama has fewer KV heads)
    hidden_dim: int = 768            # hidden_size / n_embd
    intermediate_dim: int = 3072     # ffn hidden dim (4x hidden for GPT-2)
    max_position_embeddings: int = 1024
    layer_norm_epsilon: float = 1e-5

    # Activation
    activation_function: str = "gelu"  # 'gelu' for GPT-2, 'silu' for TinyLlama

    # Rope (TinyLlama only)
    rope_theta: float = 10000.0
    use_rope: bool = False

    # Attention
    head_dim: int = field(init=False)

    def __post_init__(self):
        self.head_dim = self.hidden_dim // self.n_heads


def load_config(config_path: str) -> ModelConfig:
    """
    Parse a HuggingFace config.json file and return a ModelConfig.

    Handles both GPT-2 format and LLaMA/TinyLlama format.

    Args:
        config_path: Path to config.json on disk

    Returns:
        ModelConfig instance
    """
    with open(config_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    model_type = raw.get("model_type", "gpt2")

    if model_type == "gpt2":
        return _parse_gpt2_config(raw)
    elif model_type in ("llama", "mistral"):
        return _parse_llama_config(raw)
    else:
        raise ValueError(
            f"Unsupported model_type '{model_type}'. Supported: 'gpt2', 'llama'"
        )


def _parse_gpt2_config(raw: dict) -> ModelConfig:
    """Parse GPT-2 style config.json."""
    n_heads = raw.get("n_head", raw.get("num_attention_heads", 12))
    hidden_dim = raw.get("n_embd", raw.get("hidden_size", 768))
    n_layers = raw.get("n_layer", raw.get("num_hidden_layers", 12))
    vocab_size = raw.get("vocab_size", 50257)
    # GPT-2 config stores n_inner as FFN dim; if absent, it's 4 * hidden_dim
    intermediate_dim = raw.get("n_inner") or (4 * hidden_dim)

    return ModelConfig(
        model_type="gpt2",
        vocab_size=vocab_size,
        n_layers=n_layers,
        n_heads=n_heads,
        n_kv_heads=n_heads,  # GPT-2 uses full MHA, no GQA
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        max_position_embeddings=raw.get("n_positions", 1024),
        layer_norm_epsilon=raw.get("layer_norm_epsilon", 1e-5),
        activation_function=raw.get("activation_function", "gelu"),
        use_rope=False,
    )


def _parse_llama_config(raw: dict) -> ModelConfig:
    """Parse LLaMA / TinyLlama style config.json."""
    hidden_dim = raw.get("hidden_size", 2048)
    n_heads = raw.get("num_attention_heads", 32)
    # TinyLlama uses GQA: num_key_value_heads < num_attention_heads
    n_kv_heads = raw.get("num_key_value_heads", n_heads)

    return ModelConfig(
        model_type="llama",
        vocab_size=raw.get("vocab_size", 32000),
        n_layers=raw.get("num_hidden_layers", 22),
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        hidden_dim=hidden_dim,
        intermediate_dim=raw.get("intermediate_size", 5632),
        max_position_embeddings=raw.get("max_position_embeddings", 2048),
        layer_norm_epsilon=raw.get("rms_norm_eps", 1e-5),
        activation_function=raw.get("hidden_act", "silu"),
        rope_theta=raw.get("rope_theta", 10000.0),
        use_rope=True,
    )
