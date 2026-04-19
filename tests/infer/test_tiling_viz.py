"""
test_tiling_viz.py — Tests for the tiling visualizer.

Tests that the visualizer runs without error and produces
non-empty matplotlib Figure objects. Does not test visual output.
"""

import pytest
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for testing

from orian_infer.attention.tiling_visualizer import (
    visualize_tiling,
    visualize_memory_comparison,
)


class TestVisualizeTiling:
    def test_returns_figure(self):
        fig = visualize_tiling(seq_len=64, tile_size=16, show=False)
        assert fig is not None

    def test_figure_has_two_axes(self):
        fig = visualize_tiling(seq_len=64, tile_size=16, show=False)
        assert len(fig.axes) == 2

    def test_various_seq_lengths(self):
        for seq_len in [32, 64, 128]:
            fig = visualize_tiling(seq_len=seq_len, tile_size=16, show=False)
            assert fig is not None

    def test_various_tile_sizes(self):
        for tile_size in [8, 16, 32]:
            fig = visualize_tiling(seq_len=64, tile_size=tile_size, show=False)
            assert fig is not None

    def test_save_to_file(self, tmp_path):
        out = tmp_path / "tiling.png"
        fig = visualize_tiling(seq_len=32, tile_size=8, save_path=str(out), show=False)
        assert fig is not None
        assert out.exists()
        assert out.stat().st_size > 0


class TestVisualizeMemoryComparison:
    def test_returns_figure(self):
        fig = visualize_memory_comparison(
            seq_lengths=[32, 64, 128],
            tile_size=32,
            show=False,
        )
        assert fig is not None

    def test_figure_has_one_axis(self):
        fig = visualize_memory_comparison(
            seq_lengths=[64, 128],
            tile_size=32,
            show=False,
        )
        assert len(fig.axes) == 1

    def test_save_to_file(self, tmp_path):
        out = tmp_path / "memory.png"
        fig = visualize_memory_comparison(
            seq_lengths=[64, 128, 256],
            tile_size=64,
            save_path=str(out),
            show=False,
        )
        assert fig is not None
        assert out.exists()
        assert out.stat().st_size > 0
