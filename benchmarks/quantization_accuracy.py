"""
quantization_accuracy.py — Quantization error vs compression tradeoff.

Usage:
    python benchmarks/quantization_accuracy.py
"""

import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from orian_infer.quantization.quantizer import quantize_weight
from orian_infer.quantization.dequant import dequantize
from orian_infer.quantization.error_analysis import compute_layer_error

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


def main():
    rng = np.random.default_rng(42)
    sizes = [(64, 128), (128, 256), (256, 512), (512, 768), (768, 3072)]
    results = []

    print(f"{'Shape':<20} {'Mode':<12} {'MSE':>10} {'PSNR dB':>10} {'Compression':>12}")
    print("─" * 68)

    for shape in sizes:
        w = rng.standard_normal(shape).astype(np.float32)
        for mode in ("per_channel", "per_tensor"):
            err = compute_layer_error(f"{shape}", w, mode=mode)
            print(
                f"{str(shape):<20} {mode:<12} {err.mse:>10.6f} "
                f"{err.psnr_db:>10.2f} {err.compression_ratio:>11.2f}x"
            )
            results.append({
                "shape": list(shape),
                "mode": mode,
                "mse": err.mse,
                "psnr_db": err.psnr_db if np.isfinite(err.psnr_db) else 999.0,
                "compression_ratio": err.compression_ratio,
                "original_bytes": err.original_bytes,
                "quantized_bytes": err.quantized_bytes,
            })

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, "quantization_curve.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out}")


if __name__ == "__main__":
    main()
