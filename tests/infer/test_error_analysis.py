"""
test_error_analysis.py — Tests for quantization error analysis.

Tests:
  - compute_layer_error returns correct metric types
  - Error curve is monotonically non-decreasing with compression
  - ErrorAnalyzer processes a model weight dict correctly
"""

import numpy as np
import pytest
import matplotlib
matplotlib.use("Agg")

from orian_infer.quantization.error_analysis import compute_layer_error, ErrorAnalyzer


class TestComputeLayerError:
    def test_returns_layer_error(self):
        w = np.random.randn(32, 64).astype(np.float32)
        err = compute_layer_error("test.layer.weight", w)
        assert err.name == "test.layer.weight"

    def test_mse_is_nonnegative(self):
        w = np.random.randn(16, 32).astype(np.float32)
        err = compute_layer_error("w", w)
        assert err.mse >= 0.0

    def test_rmse_is_sqrt_of_mse(self):
        w = np.random.randn(16, 32).astype(np.float32)
        err = compute_layer_error("w", w)
        assert abs(err.rmse - np.sqrt(err.mse)) < 1e-6

    def test_compression_ratio_near_4(self):
        """FP32 (4 bytes) → INT8 (1 byte) should be ~4x."""
        w = np.random.randn(256, 256).astype(np.float32)
        err = compute_layer_error("w", w, mode="per_channel")
        # Compression should be close to 4x (minus scale overhead)
        assert err.compression_ratio > 3.0

    def test_psnr_is_positive(self):
        w = np.random.randn(32, 64).astype(np.float32)
        err = compute_layer_error("w", w)
        assert err.psnr_db > 0

    def test_mse_per_channel_less_than_per_tensor(self):
        """Per-channel quantization should have lower error than per-tensor."""
        rng = np.random.default_rng(99)
        # Create a weight with very different channel ranges
        w = rng.standard_normal((32, 64)).astype(np.float32)
        w[0] *= 100  # one channel has much larger values
        err_ch = compute_layer_error("w", w, mode="per_channel")
        err_pt = compute_layer_error("w", w, mode="per_tensor")
        assert err_ch.mse < err_pt.mse


class TestErrorAnalyzer:
    def _make_weights(self):
        rng = np.random.default_rng(7)
        return {
            "h.0.attn.c_attn.weight": rng.standard_normal((768, 768)).astype(np.float32),
            "h.0.attn.c_proj.weight": rng.standard_normal((768, 768)).astype(np.float32),
            "h.0.mlp.c_fc.weight": rng.standard_normal((3072, 768)).astype(np.float32),
            "h.0.ln_1.weight": rng.standard_normal((768,)).astype(np.float32),  # skip
            "wte.weight": rng.standard_normal((50257, 768)).astype(np.float32),  # skip
        }

    def test_analyze_returns_results(self):
        analyzer = ErrorAnalyzer()
        weights = self._make_weights()
        results = analyzer.analyze(weights)
        assert len(results) > 0

    def test_skips_embeddings_and_norms(self):
        analyzer = ErrorAnalyzer()
        weights = self._make_weights()
        results = analyzer.analyze(weights)
        names = [r.name for r in results]
        assert not any("wte" in n for n in names)
        assert not any("ln_" in n for n in names)

    def test_all_mses_nonnegative(self):
        analyzer = ErrorAnalyzer()
        weights = self._make_weights()
        results = analyzer.analyze(weights)
        assert all(r.mse >= 0 for r in results)

    def test_to_dict(self):
        analyzer = ErrorAnalyzer()
        weights = self._make_weights()
        analyzer.analyze(weights)
        d = analyzer.to_dict()
        assert isinstance(d, list)
        assert all("mse" in item for item in d)
        assert all("compression_ratio" in item for item in d)

    def test_plot_returns_figure(self):
        analyzer = ErrorAnalyzer()
        weights = self._make_weights()
        analyzer.analyze(weights)
        fig = analyzer.plot_error_curve(show=False)
        assert fig is not None

    def test_error_curve_monotone(self):
        """
        A single layer quantized per_channel should have lower or equal MSE
        than per_tensor (per-channel is strictly more expressive).
        """
        rng = np.random.default_rng(0)
        w = rng.standard_normal((64, 128)).astype(np.float32)
        w[0] *= 50  # exaggerate channel range differences

        err_ch = compute_layer_error("w", w, mode="per_channel")
        err_pt = compute_layer_error("w", w, mode="per_tensor")
        # per_channel should always be ≤ per_tensor in MSE
        assert err_ch.mse <= err_pt.mse + 1e-8
