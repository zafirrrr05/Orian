"""Weight loader package — loads GPT-2 and TinyLlama weights without transformers."""

from orian_infer.loader.model_config import ModelConfig, load_config
from orian_infer.loader.safetensors import load_safetensors
from orian_infer.loader.bin_loader import load_bin

import numpy as np
import os
import requests


_MODEL_FILES = {
    "gpt2": {
        "config": "https://huggingface.co/gpt2/resolve/main/config.json",
        "weights": "https://huggingface.co/gpt2/resolve/main/model.safetensors",
        "format": "safetensors",
    },
    "gpt2-medium": {
        "config": "https://huggingface.co/gpt2-medium/resolve/main/config.json",
        "weights": "https://huggingface.co/gpt2-medium/resolve/main/pytorch_model.bin",
        "format": "bin",
    },
    "tinyllama": {
        "config": (
            "https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0"
            "/resolve/main/config.json"
        ),
        "weights": (
            "https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0"
            "/resolve/main/model.safetensors"
        ),
        "format": "safetensors",
    },
}

_CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "orian", "models")


def _download(url: str, dest: str) -> None:
    print(f"[orian] Downloading {url} ...")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    response = requests.get(url, stream=True, timeout=300)
    response.raise_for_status()
    with open(dest, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
    print(f"[orian] Saved to {dest}")


def load_model(model_name: str) -> tuple["ModelConfig", dict[str, np.ndarray]]:
    """
    Load model config and weights for a supported model.

    Downloads from HuggingFace on first call, caches locally.

    Args:
        model_name: One of 'gpt2', 'gpt2-medium', 'tinyllama'

    Returns:
        (config, weights) where config is a ModelConfig and
        weights is dict[str, np.ndarray]
    """
    if model_name not in _MODEL_FILES:
        raise ValueError(
            f"Unknown model '{model_name}'. Supported: {list(_MODEL_FILES.keys())}"
        )

    spec = _MODEL_FILES[model_name]
    model_dir = os.path.join(_CACHE_DIR, model_name)
    os.makedirs(model_dir, exist_ok=True)

    # Config
    config_path = os.path.join(model_dir, "config.json")
    if not os.path.exists(config_path):
        _download(spec["config"], config_path)
    config = load_config(config_path)

    # Weights
    ext = "safetensors" if spec["format"] == "safetensors" else "bin"
    weights_path = os.path.join(model_dir, f"model.{ext}")
    if not os.path.exists(weights_path):
        _download(spec["weights"], weights_path)

    if spec["format"] == "safetensors":
        weights = load_safetensors(weights_path)
    else:
        weights = load_bin(weights_path)

    return config, weights


__all__ = ["load_model", "ModelConfig", "load_config", "load_safetensors", "load_bin"]
