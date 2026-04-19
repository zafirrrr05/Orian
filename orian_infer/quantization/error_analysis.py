"""
error_analysis.py — Quantization error analysis and accuracy vs compression curves.

Measures the numerical error introduced by INT8 quantization at each layer
and generates the accuracy vs compression tradeoff data used in benchmarks.

Key metrics:
  - MSE (Mean Squared Error) between FP32 and dequantized INT8 output
  - PSNR (Peak Signal-to-Noise Ratio) — higher is better
  - Perplexity (if a forward pass function is provided)
"""

import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass

from orian_infer.quantization.quantizer import quantize_weight, QuantizedWeight
from orian_infer.quantization.dequant import dequantize


@dataclass
class LayerError:
    """Quantization error statistics for a single layer."""
    name: str
    mse: float
    rmse: float
    max_abs_error: float
    psnr_db: float          # Peak signal-to-noise ratio in dB
    original_bytes: int
    quantized_bytes: int
    compression_ratio: float


def compute_layer_error(
    name: str,
    weight: np.ndarray,
    mode: str = "per_channel",
) -> LayerError:
    """
    Compute quantization error for a single weight matrix.

    Quantizes weight to INT8, dequantizes back, and computes error
    between the original and the round-tripped approximation.

    Args:
        name:   Layer name (for reporting)
        weight: FP32 weight matrix
        mode:   'per_channel' or 'per_tensor'

    Returns:
        LayerError with all error statistics
    """
    weight_f32 = weight.astype(np.float32)
    qw = quantize_weight(weight_f32, mode=mode)
    w_approx = dequantize(qw)

    diff = weight_f32 - w_approx
    mse = float(np.mean(diff ** 2))
    rmse = float(np.sqrt(mse))
    max_abs_error = float(np.abs(diff).max())

    # PSNR: 10 * log10(signal_power / noise_power)
    signal_power = float(np.mean(weight_f32 ** 2))
    if mse > 0 and signal_power > 0:
        psnr_db = 10 * np.log10(signal_power / mse)
    else:
        psnr_db = float("inf")

    original_bytes = weight_f32.nbytes
    quantized_bytes = qw.data.nbytes + qw.scale.nbytes
    compression_ratio = original_bytes / quantized_bytes if quantized_bytes > 0 else 1.0

    return LayerError(
        name=name,
        mse=mse,
        rmse=rmse,
        max_abs_error=max_abs_error,
        psnr_db=psnr_db,
        original_bytes=original_bytes,
        quantized_bytes=quantized_bytes,
        compression_ratio=compression_ratio,
    )


class ErrorAnalyzer:
    """
    Analyzes quantization error across a full model's weight dict.

    Usage:
        analyzer = ErrorAnalyzer()
        analyzer.analyze(weights)
        analyzer.print_summary()
        analyzer.plot_error_curve()
    """

    def __init__(self, mode: str = "per_channel") -> None:
        self.mode = mode
        self.results: list[LayerError] = []

    def analyze(self, weights: dict[str, np.ndarray]) -> list[LayerError]:
        """
        Compute quantization error for every weight in the dict.

        Skips biases, embeddings, and 1D tensors (only quantizes linear layers).

        Args:
            weights: Dict of {name: FP32 array}

        Returns:
            List of LayerError for each analyzed layer
        """
        self.results = []
        skip_keys = ["bias", "ln_", "layer_norm", "layernorm", "wpe", "wte", "embed"]

        for name, arr in weights.items():
            should_skip = any(sk in name.lower() for sk in skip_keys)
            if should_skip or arr.ndim < 2:
                continue
            error = compute_layer_error(name, arr, mode=self.mode)
            self.results.append(error)

        return self.results

    def print_summary(self) -> None:
        """Print a table of per-layer quantization errors."""
        if not self.results:
            print("No results. Call analyze() first.")
            return

        print(f"\n{'Layer':<50} {'MSE':>12} {'PSNR (dB)':>12} {'Compression':>12}")
        print("-" * 88)
        for r in self.results:
            name_short = r.name[-48:] if len(r.name) > 48 else r.name
            print(
                f"{name_short:<50} {r.mse:>12.6f} {r.psnr_db:>12.2f} "
                f"{r.compression_ratio:>11.2f}x"
            )
        print("-" * 88)

        avg_mse = np.mean([r.mse for r in self.results])
        avg_psnr = np.mean([r.psnr_db for r in self.results if np.isfinite(r.psnr_db)])
        total_original = sum(r.original_bytes for r in self.results)
        total_quantized = sum(r.quantized_bytes for r in self.results)
        overall_compression = total_original / total_quantized if total_quantized else 1.0

        print(f"\nAverage MSE:        {avg_mse:.6f}")
        print(f"Average PSNR:       {avg_psnr:.2f} dB")
        print(f"Overall compression: {overall_compression:.2f}x")
        print(
            f"Weight memory: {total_original / 1024**2:.1f}MB → "
            f"{total_quantized / 1024**2:.1f}MB"
        )

    def plot_error_curve(
        self,
        save_path: str | None = None,
        show: bool = True,
    ) -> plt.Figure:
        """
        Plot quantization error (MSE) and PSNR per layer.

        Args:
            save_path: If provided, save to this path
            show:      If True, call plt.show()

        Returns:
            matplotlib Figure
        """
        if not self.results:
            raise RuntimeError("No results. Call analyze() first.")

        names = [r.name.split(".")[-2] + "." + r.name.split(".")[-1] for r in self.results]
        mses = [r.mse for r in self.results]
        psnrs = [min(r.psnr_db, 100) for r in self.results]

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))
        fig.patch.set_facecolor("#0d1117")

        for ax in (ax1, ax2):
            ax.set_facecolor("#161b22")
            ax.tick_params(colors="#8b949e")
            for spine in ax.spines.values():
                spine.set_edgecolor("#30363d")

        x = np.arange(len(names))

        ax1.bar(x, mses, color="#388bfd", alpha=0.85)
        ax1.set_ylabel("MSE (lower = better)", color="#8b949e")
        ax1.set_title("Quantization Error per Layer — MSE", color="white", fontweight="bold")
        ax1.axhline(np.mean(mses), color="#f85149", linestyle="--", label=f"Mean MSE: {np.mean(mses):.4f}")
        ax1.legend(facecolor="#21262d", edgecolor="#30363d", labelcolor="white")

        ax2.bar(x, psnrs, color="#3fb950", alpha=0.85)
        ax2.set_ylabel("PSNR in dB (higher = better)", color="#8b949e")
        ax2.set_title("Quantization Quality per Layer — PSNR", color="white", fontweight="bold")
        ax2.axhline(np.mean(psnrs), color="#f85149", linestyle="--", label=f"Mean PSNR: {np.mean(psnrs):.1f} dB")
        ax2.legend(facecolor="#21262d", edgecolor="#30363d", labelcolor="white")

        # Shared x-axis labels (show every Nth label if too many)
        step = max(1, len(names) // 20)
        for ax in (ax1, ax2):
            ax.set_xticks(x[::step])
            ax.set_xticklabels(names[::step], rotation=45, ha="right", fontsize=7, color="#8b949e")

        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        if show:
            plt.show()

        return fig

    def to_dict(self) -> list[dict]:
        """Return results as a list of dicts (for JSON serialization)."""
        return [
            {
                "name": r.name,
                "mse": r.mse,
                "rmse": r.rmse,
                "max_abs_error": r.max_abs_error,
                "psnr_db": r.psnr_db if np.isfinite(r.psnr_db) else 999.0,
                "compression_ratio": r.compression_ratio,
                "original_bytes": r.original_bytes,
                "quantized_bytes": r.quantized_bytes,
            }
            for r in self.results
        ]
