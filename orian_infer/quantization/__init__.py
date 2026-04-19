"""Quantization package — FP32 → INT8 post-training quantization from scratch."""

from orian_infer.quantization.quantizer import quantize_weight, QuantizedWeight
from orian_infer.quantization.dequant import dequantize, quantized_matmul
from orian_infer.quantization.calibration import calibrate_model
from orian_infer.quantization.error_analysis import compute_layer_error, ErrorAnalyzer

__all__ = [
    "quantize_weight",
    "QuantizedWeight",
    "dequantize",
    "quantized_matmul",
    "calibrate_model",
    "compute_layer_error",
    "ErrorAnalyzer",
]
