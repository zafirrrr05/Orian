"""
test_quantization.py — Tests for quantization, dequantization, and matmul.
"""

import numpy as np
import pytest
from orian_infer.quantization.quantizer import (
    quantize_weight,
    QuantizedWeight,
    quantize_model_weights,
    memory_reduction_factor,
)
from orian_infer.quantization.dequant import dequantize, quantized_matmul, linear


class TestQuantizeWeight:
    def test_output_is_int8(self):
        w = np.random.randn(64, 128).astype(np.float32)
        qw = quantize_weight(w)
        assert qw.data.dtype == np.int8

    def test_output_shape_preserved(self):
        w = np.random.randn(32, 64).astype(np.float32)
        qw = quantize_weight(w)
        assert qw.data.shape == (32, 64)

    def test_per_channel_scale_shape(self):
        w = np.random.randn(16, 32).astype(np.float32)
        qw = quantize_weight(w, mode="per_channel")
        assert qw.scale.shape == (16,)  # one per output channel

    def test_per_tensor_scale_scalar(self):
        w = np.random.randn(16, 32).astype(np.float32)
        qw = quantize_weight(w, mode="per_tensor")
        assert qw.scale.shape == (1,)

    def test_int8_values_in_range(self):
        w = np.random.randn(64, 64).astype(np.float32)
        qw = quantize_weight(w)
        assert qw.data.min() >= -128
        assert qw.data.max() <= 127

    def test_zero_weight_handled(self):
        w = np.zeros((8, 8), dtype=np.float32)
        qw = quantize_weight(w)
        assert qw.data.dtype == np.int8
        assert (qw.data == 0).all()

    def test_original_shape_stored(self):
        w = np.random.randn(4, 8, 16).astype(np.float32)
        qw = quantize_weight(w, mode="per_tensor")
        assert qw.original_shape == (4, 8, 16)

    def test_mode_stored(self):
        w = np.random.randn(8, 8).astype(np.float32)
        qw = quantize_weight(w, mode="per_channel")
        assert qw.mode == "per_channel"


class TestDequantize:
    def test_dequantize_shape_preserved(self):
        w = np.random.randn(32, 64).astype(np.float32)
        qw = quantize_weight(w)
        w_approx = dequantize(qw)
        assert w_approx.shape == w.shape

    def test_dequantize_dtype_float32(self):
        w = np.random.randn(8, 8).astype(np.float32)
        qw = quantize_weight(w)
        w_approx = dequantize(qw)
        assert w_approx.dtype == np.float32

    def test_dequantize_mse_low(self):
        """MSE between original and dequantized should be small."""
        w = np.random.randn(64, 128).astype(np.float32)
        qw = quantize_weight(w, mode="per_channel")
        w_approx = dequantize(qw)
        mse = float(np.mean((w - w_approx) ** 2))
        assert mse < 0.01, f"MSE too high: {mse}"

    def test_dequantize_per_tensor(self):
        w = np.random.randn(16, 32).astype(np.float32)
        qw = quantize_weight(w, mode="per_tensor")
        w_approx = dequantize(qw)
        mse = float(np.mean((w - w_approx) ** 2))
        assert mse < 0.05


class TestQuantizedMatmul:
    def test_output_shape(self):
        x = np.random.randn(4, 64).astype(np.float32)
        w = np.random.randn(32, 64).astype(np.float32)
        qw = quantize_weight(w)
        out = quantized_matmul(x, qw)
        assert out.shape == (4, 32)

    def test_close_to_fp32_matmul(self):
        rng = np.random.default_rng(42)
        x = rng.standard_normal((8, 64)).astype(np.float32)
        w = rng.standard_normal((32, 64)).astype(np.float32)
        qw = quantize_weight(w, mode="per_channel")
        fp32_out = x @ w.T
        int8_out = quantized_matmul(x, qw)
        rel_error = np.abs(fp32_out - int8_out).mean() / (np.abs(fp32_out).mean() + 1e-8)
        assert rel_error < 0.05, f"Relative error too high: {rel_error}"

    def test_with_bias(self):
        x = np.random.randn(2, 32).astype(np.float32)
        w = np.random.randn(16, 32).astype(np.float32)
        bias = np.random.randn(16).astype(np.float32)
        qw = quantize_weight(w)
        out = quantized_matmul(x, qw, bias=bias)
        assert out.shape == (2, 16)


class TestLinear:
    def test_fp32_weight(self):
        x = np.random.randn(3, 16).astype(np.float32)
        w = np.random.randn(8, 16).astype(np.float32)
        out = linear(x, w)
        expected = x @ w.T
        np.testing.assert_allclose(out, expected, atol=1e-5)

    def test_quantized_weight(self):
        x = np.random.randn(3, 16).astype(np.float32)
        w = np.random.randn(8, 16).astype(np.float32)
        qw = quantize_weight(w)
        out = linear(x, qw)
        assert out.shape == (3, 8)


class TestModelQuantization:
    def test_quantize_model_weights(self):
        weights = {
            "h.0.attn.c_attn.weight": np.random.randn(768 * 3, 768).astype(np.float32),
            "h.0.attn.c_proj.bias": np.random.randn(768).astype(np.float32),
            "wte.weight": np.random.randn(50257, 768).astype(np.float32),
        }
        quantized = quantize_model_weights(weights)
        # Weight matrix should be quantized
        assert isinstance(quantized["h.0.attn.c_attn.weight"], QuantizedWeight)
        # Bias should be kept as FP32
        assert isinstance(quantized["h.0.attn.c_proj.bias"], np.ndarray)
        # Embedding should be kept as FP32
        assert isinstance(quantized["wte.weight"], np.ndarray)

    def test_memory_reduction(self):
        weights = {
            "layer.weight": np.random.randn(256, 256).astype(np.float32),
        }
        quantized = quantize_model_weights(weights)
        ratio = memory_reduction_factor(weights, quantized)
        # INT8 is 1/4 the size of FP32, minus scale overhead
        assert ratio > 3.0, f"Expected >3x reduction, got {ratio:.2f}x"
