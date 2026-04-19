"""
quantizer.py — Per-channel and per-tensor FP32 → INT8 quantization.

Implements symmetric uniform quantization:
  scale     = max(abs(w)) / 127   (per output channel)
  w_int8    = clip(round(w / scale), -128, 127)

The scale is stored alongside the INT8 weights and used at inference
time to recover an approximate FP32 value via dequantization.

Symmetric quantization (zero-point = 0) is used because it is simpler
and works well for weight-only quantization of transformer models.
"""

import numpy as np
from dataclasses import dataclass


@dataclass
class QuantizedWeight:
    """
    Container for a quantized weight matrix.

    Attributes:
        data:         INT8 weight array, same shape as original
        scale:        FP32 scale factors, shape (out_features,) per-channel
                      or scalar for per-tensor
        original_shape: Original FP32 weight shape
        mode:         'per_channel' or 'per_tensor'
    """
    data: np.ndarray       # dtype int8
    scale: np.ndarray      # dtype float32
    original_shape: tuple
    mode: str


def quantize_weight(
    weight: np.ndarray,
    mode: str = "per_channel",
) -> QuantizedWeight:
    """
    Quantize a FP32 weight matrix to INT8.

    For 2D weight matrices (out_features, in_features):
      - per_channel: one scale per output channel (row)
      - per_tensor:  one global scale for the entire matrix

    For 1D biases or embeddings, per_tensor is used regardless.

    Args:
        weight: FP32 numpy array of any shape
        mode:   'per_channel' (default) or 'per_tensor'

    Returns:
        QuantizedWeight with INT8 data and scale factors
    """
    weight = weight.astype(np.float32)
    original_shape = weight.shape

    if weight.ndim < 2 or mode == "per_tensor":
        return _quantize_per_tensor(weight, original_shape)
    else:
        return _quantize_per_channel(weight, original_shape)


def _quantize_per_channel(
    weight: np.ndarray,
    original_shape: tuple,
) -> QuantizedWeight:
    """
    Quantize with a separate scale per output channel (first dimension).

    Each row of the weight matrix gets its own scale = max(abs(row)) / 127.
    This gives better accuracy than per-tensor because different output
    channels can have very different value ranges.
    """
    # Flatten to 2D: (out_features, -1)
    w2d = weight.reshape(weight.shape[0], -1)
    out_features = w2d.shape[0]

    # Per-channel scale: shape (out_features,)
    max_vals = np.abs(w2d).max(axis=1)
    # Avoid division by zero for zero rows
    max_vals = np.where(max_vals == 0, 1.0, max_vals)
    scale = (max_vals / 127.0).astype(np.float32)

    # Quantize: scale shape (out_features, 1) for broadcasting
    w_scaled = w2d / scale[:, np.newaxis]
    w_int8 = np.clip(np.round(w_scaled), -128, 127).astype(np.int8)
    w_int8 = w_int8.reshape(original_shape)

    return QuantizedWeight(
        data=w_int8,
        scale=scale,
        original_shape=original_shape,
        mode="per_channel",
    )


def _quantize_per_tensor(
    weight: np.ndarray,
    original_shape: tuple,
) -> QuantizedWeight:
    """
    Quantize with a single scale for the entire tensor.

    scale = max(abs(weight)) / 127
    """
    max_val = np.abs(weight).max()
    if max_val == 0:
        max_val = 1.0
    scale = np.float32(max_val / 127.0)

    w_scaled = weight / scale
    w_int8 = np.clip(np.round(w_scaled), -128, 127).astype(np.int8)

    return QuantizedWeight(
        data=w_int8,
        scale=np.array([scale], dtype=np.float32),
        original_shape=original_shape,
        mode="per_tensor",
    )


def quantize_model_weights(
    weights: dict[str, np.ndarray],
    mode: str = "per_channel",
    skip_keys: list[str] | None = None,
) -> dict[str, QuantizedWeight | np.ndarray]:
    """
    Quantize all weight matrices in a model weights dict.

    Biases, layer norms, and embeddings are typically kept in FP32
    because they are small and sensitive to precision.

    Args:
        weights:   Dict of {name: FP32 array}
        mode:      'per_channel' or 'per_tensor'
        skip_keys: List of key substrings to skip quantization
                   (default: bias, ln, layernorm, embed)

    Returns:
        Dict of {name: QuantizedWeight or np.ndarray}
        Skipped keys retain their original FP32 arrays.
    """
    if skip_keys is None:
        skip_keys = ["bias", "ln_", "layer_norm", "layernorm", "embed", "wpe", "wte"]

    result: dict[str, QuantizedWeight | np.ndarray] = {}

    for name, arr in weights.items():
        should_skip = any(sk in name.lower() for sk in skip_keys)
        if should_skip or arr.ndim < 2:
            result[name] = arr
        else:
            result[name] = quantize_weight(arr, mode=mode)

    return result


def memory_reduction_factor(
    weights: dict[str, np.ndarray],
    quantized: dict[str, "QuantizedWeight | np.ndarray"],
) -> float:
    """
    Compute the ratio of original FP32 bytes to quantized bytes.

    A factor of 4.0 means the quantized model uses 4x less memory.

    Args:
        weights:   Original FP32 weight dict
        quantized: Quantized weight dict

    Returns:
        Reduction factor (original_bytes / quantized_bytes)
    """
    original_bytes = sum(arr.nbytes for arr in weights.values())

    quantized_bytes = 0
    for val in quantized.values():
        if isinstance(val, QuantizedWeight):
            quantized_bytes += val.data.nbytes + val.scale.nbytes
        else:
            quantized_bytes += val.nbytes

    if quantized_bytes == 0:
        return 1.0
    return original_bytes / quantized_bytes
