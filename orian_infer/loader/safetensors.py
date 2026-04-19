"""
safetensors.py — Parses HuggingFace .safetensors binary format.

The safetensors format is:
  [8 bytes: header_size (uint64 LE)]
  [header_size bytes: JSON header]
  [raw tensor data]

The JSON header maps tensor names to:
  { "dtype": "F32", "shape": [768, 768], "data_offsets": [start, end] }

All offsets in data_offsets are relative to the start of the tensor data
region (i.e., after the 8-byte size + header bytes).

Reference: https://huggingface.co/docs/safetensors/index
"""

import json
import struct
import numpy as np


# Map safetensors dtype strings to numpy dtypes
_DTYPE_MAP: dict[str, np.dtype] = {
    "F64": np.dtype("float64"),
    "F32": np.dtype("float32"),
    "F16": np.dtype("float16"),
    "BF16": np.dtype("float16"),  # BF16 stored as uint16, we treat as float16
    "I64": np.dtype("int64"),
    "I32": np.dtype("int32"),
    "I16": np.dtype("int16"),
    "I8": np.dtype("int8"),
    "U8": np.dtype("uint8"),
    "BOOL": np.dtype("bool"),
}


def load_safetensors(path: str) -> dict[str, np.ndarray]:
    """
    Load a .safetensors file and return a dict of {tensor_name: np.ndarray}.

    All tensors are returned as float32 numpy arrays regardless of their
    stored dtype, for compatibility with the rest of Orian Infer.

    Args:
        path: Path to the .safetensors file

    Returns:
        dict mapping tensor name → np.ndarray (float32)
    """
    with open(path, "rb") as f:
        # Read 8-byte header size (little-endian uint64)
        header_size_bytes = f.read(8)
        if len(header_size_bytes) < 8:
            raise ValueError(f"File too small to be a valid safetensors file: {path}")
        header_size = struct.unpack("<Q", header_size_bytes)[0]

        # Read and parse JSON header
        header_bytes = f.read(header_size)
        header: dict = json.loads(header_bytes.decode("utf-8"))

        # Read all tensor data into memory
        tensor_data = f.read()

    weights: dict[str, np.ndarray] = {}

    for name, meta in header.items():
        if name == "__metadata__":
            continue

        dtype_str: str = meta["dtype"]
        shape: list[int] = meta["shape"]
        start, end = meta["data_offsets"]

        numpy_dtype = _DTYPE_MAP.get(dtype_str)
        if numpy_dtype is None:
            raise ValueError(f"Unsupported dtype '{dtype_str}' for tensor '{name}'")

        raw_bytes = tensor_data[start:end]
        tensor = np.frombuffer(raw_bytes, dtype=numpy_dtype)

        if shape:
            tensor = tensor.reshape(shape)

        # Convert everything to float32 for uniform downstream processing
        if tensor.dtype != np.float32:
            tensor = tensor.astype(np.float32)

        # Normalize key names: remove "transformer." prefix for GPT-2
        normalized_name = _normalize_key(name)
        weights[normalized_name] = tensor

    return weights


def _normalize_key(name: str) -> str:
    """
    Normalize HuggingFace weight names to a consistent internal format.

    GPT-2 keys from safetensors look like:
      'transformer.wte.weight' → 'wte.weight'
      'transformer.h.0.attn.c_attn.weight' → 'h.0.attn.c_attn.weight'
      'lm_head.weight' → 'lm_head.weight'

    LLaMA keys look like:
      'model.embed_tokens.weight' → 'embed_tokens.weight'
      'model.layers.0.self_attn.q_proj.weight' → 'layers.0.self_attn.q_proj.weight'
    """
    if name.startswith("transformer."):
        return name[len("transformer."):]
    if name.startswith("model."):
        return name[len("model."):]
    return name
