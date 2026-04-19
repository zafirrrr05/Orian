"""
vocab.py — Loads vocabulary and BPE merge rules from a HuggingFace tokenizer.json.

HuggingFace stores the tokenizer in a JSON file with the following structure:
  {
    "model": {
      "vocab": { "<token>": <id>, ... },
      "merges": ["Ġ t", "Ġ a", ...]
    }
  }

This module parses that file and returns plain Python dicts/lists —
no transformers dependency at runtime.
"""

import json
import os
import re
import requests


# Known tokenizer.json URLs for supported models
_TOKENIZER_URLS = {
    "gpt2": "https://huggingface.co/gpt2/resolve/main/tokenizer.json",
    "gpt2-medium": "https://huggingface.co/gpt2-medium/resolve/main/tokenizer.json",
    "tinyllama": (
        "https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        "/resolve/main/tokenizer.json"
    ),
}

_CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "orian", "tokenizers")


def _cache_path(model_name: str) -> str:
    os.makedirs(_CACHE_DIR, exist_ok=True)
    safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", model_name)
    return os.path.join(_CACHE_DIR, f"{safe_name}_tokenizer.json")


def _download_tokenizer_json(model_name: str) -> dict:
    """Download tokenizer.json from HuggingFace and cache locally."""
    path = _cache_path(model_name)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    url = _TOKENIZER_URLS.get(model_name)
    if url is None:
        raise ValueError(
            f"Unknown model '{model_name}'. "
            f"Supported: {list(_TOKENIZER_URLS.keys())}"
        )

    print(f"[orian] Downloading tokenizer for '{model_name}' from HuggingFace...")
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    data = response.json()

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    print(f"[orian] Tokenizer cached to {path}")
    return data


def load_vocab(model_name: str) -> dict[str, int]:
    """
    Return the vocabulary as a dict mapping token string → token ID.

    Args:
        model_name: One of 'gpt2', 'gpt2-medium', 'tinyllama'

    Returns:
        vocab: dict[str, int]
    """
    data = _download_tokenizer_json(model_name)
    model_section = data.get("model", {})
    vocab = model_section.get("vocab", {})
    if not vocab:
        raise ValueError(f"No vocab found in tokenizer.json for '{model_name}'")
    return vocab


def load_merges(model_name: str) -> list[tuple[str, str]]:
    """
    Return BPE merge rules as a list of (token_a, token_b) tuples,
    in priority order (index 0 = highest priority merge).

    Args:
        model_name: One of 'gpt2', 'gpt2-medium', 'tinyllama'

    Returns:
        merges: list[tuple[str, str]]
    """
    data = _download_tokenizer_json(model_name)
    model_section = data.get("model", {})
    raw_merges = model_section.get("merges", [])
    if not raw_merges:
        raise ValueError(f"No merges found in tokenizer.json for '{model_name}'")

    result = []
    for entry in raw_merges:
        if isinstance(entry, str):
            parts = entry.split(" ", 1)
            if len(parts) == 2:
                result.append((parts[0], parts[1]))
        elif isinstance(entry, list) and len(entry) == 2:
            result.append((entry[0], entry[1]))
    return result


def load_vocab_and_merges(
    model_name: str,
) -> tuple[dict[str, int], list[tuple[str, str]]]:
    """
    Convenience function — returns (vocab, merges) in one call.

    Args:
        model_name: One of 'gpt2', 'gpt2-medium', 'tinyllama'

    Returns:
        (vocab, merges)
    """
    data = _download_tokenizer_json(model_name)
    model_section = data.get("model", {})
    vocab = model_section.get("vocab", {})
    raw_merges = model_section.get("merges", [])

    merges = []
    for entry in raw_merges:
        if isinstance(entry, str):
            parts = entry.split(" ", 1)
            if len(parts) == 2:
                merges.append((parts[0], parts[1]))
        elif isinstance(entry, list) and len(entry) == 2:
            merges.append((entry[0], entry[1]))

    return vocab, merges
