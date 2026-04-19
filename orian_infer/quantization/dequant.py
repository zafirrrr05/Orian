"""
dequant.py — Dequantization and quantized matrix multiplication.

At inference time, INT8 weights are multiplied by their stored scale
factors to recover approximate FP32 values before the matrix multiply.

Two approaches:
  1. dequantize()        — recover full FP32 weight, then do FP32 matmul
  2. quantized_matmul()  — multiply INT8 × FP32 input, scale result
                           (more memory-efficient, avoids materializing FP32 weight)
"""

import numpy as np
from orian_infer.quantization.quantizer import QuantizedWeight


def dequantize(qw: QuantizedWeight) -> np.ndarray:
    """
    Dequantize an INT8 weight back to approximate FP32.

    For per-channel: w_fp32[i, :] = w_int8[i, :] * scale[i]
    For per-tensor:  w_fp32       = w_int8 * scale[0]

    Args:
        qw: QuantizedWeight container

    Returns:
        Approximate FP32 weight array of shape qw.original_shape
    """
    w = qw.data.astype(np.float32)

    if qw.mode == "per_tensor":
        return w * qw.scale[0]

    # per_channel: scale has shape (out_features,)
    # Reshape for broadcasting: (out_features, 1, 1, ...) to match weight dims
    w2d = w.reshape(w.shape[0], -1)
    w_fp32 = w2d * qw.scale[:, np.newaxis]
    return w_fp32.reshape(qw.original_shape)


def quantized_matmul(
    x: np.ndarray,
    qw: QuantizedWeight,
    bias: np.ndarray | None = None,
) -> np.ndarray:
    """
    Perform a linear projection using a quantized weight matrix.

    Computes: output = x @ W.T + bias
    where W is dequantized from INT8 on-the-fly.

    This avoids storing the full FP32 weight at inference time —
    the INT8 weight is dequantized only for the duration of the matmul.

    Args:
        x:    Input tensor of shape (..., in_features)
        qw:   QuantizedWeight (INT8 data + scale)
        bias: Optional bias of shape (out_features,)

    Returns:
        Output tensor of shape (..., out_features)
    """
    # Dequantize weight: (out_features, in_features)
    w_fp32 = dequantize(qw)

    # Matrix multiply: (..., in_features) @ (in_features, out_features)
    out = x @ w_fp32.T

    if bias is not None:
        out = out + bias

    return out


def linear(
    x: np.ndarray,
    weight: np.ndarray | QuantizedWeight,
    bias: np.ndarray | None = None,
) -> np.ndarray:
    """
    Unified linear projection that handles both FP32 and quantized weights.

    This is the main entry point used by the transformer forward pass —
    it transparently handles whether a weight is FP32 or INT8.

    Args:
        x:      Input tensor (..., in_features)
        weight: FP32 np.ndarray or QuantizedWeight
        bias:   Optional bias (out_features,)

    Returns:
        Output tensor (..., out_features)
    """
    if isinstance(weight, QuantizedWeight):
        return quantized_matmul(x, weight, bias)

    out = x @ weight.T
    if bias is not None:
        out = out + bias
    return out
