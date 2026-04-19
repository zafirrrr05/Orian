"""
tiling_visualizer.py — Visualizes Flash Attention tiling vs naive attention.

Generates a matplotlib heatmap showing:
  - Which (Q_tile, KV_tile) pairs are computed and in what order
  - How the tiled pattern differs from naive full-matrix attention
  - Memory access patterns for both approaches

This is a key GitHub demo artifact — makes the flash attention algorithm
visually intuitive for recruiters and reviewers.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap


def visualize_tiling(
    seq_len: int = 128,
    tile_size: int = 32,
    save_path: str | None = None,
    show: bool = True,
) -> plt.Figure:
    """
    Generate a side-by-side visualization of naive vs flash attention
    memory access patterns.

    Args:
        seq_len:   Sequence length (determines matrix size)
        tile_size: Tile size used in flash attention
        save_path: If provided, save figure to this path
        show:      If True, call plt.show()

    Returns:
        matplotlib Figure object
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor("#0d1117")

    _plot_naive_attention(axes[0], seq_len)
    _plot_flash_attention(axes[1], seq_len, tile_size)

    fig.suptitle(
        "Flash Attention vs Naive Attention — Memory Access Patterns",
        fontsize=14,
        color="white",
        fontweight="bold",
        y=1.02,
    )

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())

    if show:
        plt.show()

    return fig


def _plot_naive_attention(ax: plt.Axes, seq_len: int) -> None:
    """Draw the naive attention full-matrix access pattern."""
    ax.set_facecolor("#161b22")

    # Full matrix — everything is accessed at once
    matrix = np.ones((seq_len, seq_len))

    # Causal mask — lower triangle
    causal = np.tril(matrix)

    ax.imshow(
        causal,
        cmap="Blues",
        aspect="auto",
        origin="upper",
        vmin=0,
        vmax=1.5,
    )

    ax.set_title(
        f"Naive Attention\nMaterializes full {seq_len}×{seq_len} matrix at once\n"
        f"Peak memory: O(N²) = {seq_len * seq_len:,} elements",
        color="white",
        fontsize=10,
        pad=10,
    )
    ax.set_xlabel("Key position", color="#8b949e")
    ax.set_ylabel("Query position", color="#8b949e")
    ax.tick_params(colors="#8b949e")

    for spine in ax.spines.values():
        spine.set_edgecolor("#30363d")

    # Annotate memory cost
    ax.text(
        0.5, 0.02,
        f"⚠ {seq_len * seq_len * 4 / 1024:.1f} KB for float32",
        transform=ax.transAxes,
        ha="center",
        color="#f85149",
        fontsize=9,
    )


def _plot_flash_attention(ax: plt.Axes, seq_len: int, tile_size: int) -> None:
    """Draw the flash attention tiling pattern with computation order."""
    ax.set_facecolor("#161b22")

    n_tiles = (seq_len + tile_size - 1) // tile_size
    tile_matrix = np.zeros((seq_len, seq_len))

    # Color each tile by its computation order
    order = 0
    tile_order = {}
    for i in range(n_tiles):         # Q tile (row)
        for j in range(n_tiles):     # KV tile (col)
            q_start = i * tile_size
            q_end = min(q_start + tile_size, seq_len)
            kv_start = j * tile_size
            kv_end = min(kv_start + tile_size, seq_len)

            # Only compute tiles where at least some Q positions attend to KV positions
            # (causal: q_start <= kv_end)
            if q_start >= kv_start:  # causal: only lower triangle tiles
                tile_matrix[q_start:q_end, kv_start:kv_end] = order + 1
                tile_order[(i, j)] = order
                order += 1

    # Custom colormap: white → orange → red (computation order)
    colors_list = ["#161b22", "#1f6feb", "#388bfd", "#58a6ff", "#79c0ff"]
    cmap = LinearSegmentedColormap.from_list("tiles", colors_list, N=max(order, 1))

    ax.imshow(
        tile_matrix,
        cmap=cmap,
        aspect="auto",
        origin="upper",
        vmin=0,
        vmax=max(order, 1),
    )

    # Draw tile grid lines
    for t in range(0, seq_len, tile_size):
        ax.axhline(t - 0.5, color="#30363d", linewidth=0.8)
        ax.axvline(t - 0.5, color="#30363d", linewidth=0.8)

    # Annotate tile computation order
    for (i, j), ord_val in tile_order.items():
        q_center = i * tile_size + tile_size / 2
        kv_center = j * tile_size + tile_size / 2
        if q_center < seq_len and kv_center < seq_len:
            ax.text(
                kv_center, q_center,
                str(ord_val + 1),
                ha="center", va="center",
                color="white",
                fontsize=max(6, 10 - n_tiles),
                fontweight="bold",
            )

    tiles_computed = order
    total_tiles = n_tiles * n_tiles
    tile_mem = tile_size * tile_size * 4 / 1024

    ax.set_title(
        f"Flash Attention (tile_size={tile_size})\n"
        f"Computes {tiles_computed}/{total_tiles} tiles sequentially\n"
        f"Peak memory: O(tile²) = {tile_mem:.1f} KB per tile",
        color="white",
        fontsize=10,
        pad=10,
    )
    ax.set_xlabel("Key tile", color="#8b949e")
    ax.set_ylabel("Query tile", color="#8b949e")
    ax.tick_params(colors="#8b949e")

    for spine in ax.spines.values():
        spine.set_edgecolor("#30363d")

    # Memory savings annotation
    naive_mem = seq_len * seq_len * 4 / 1024
    savings = (1 - tile_mem / naive_mem) * 100
    ax.text(
        0.5, 0.02,
        f"✓ {savings:.0f}% less peak memory per tile vs naive",
        transform=ax.transAxes,
        ha="center",
        color="#3fb950",
        fontsize=9,
    )

    # Legend
    patches = [
        mpatches.Patch(color="#1f6feb", label="Early tiles (computed first)"),
        mpatches.Patch(color="#79c0ff", label="Late tiles (computed last)"),
        mpatches.Patch(color="#161b22", label="Skipped (causal mask)"),
    ]
    ax.legend(
        handles=patches,
        loc="upper right",
        fontsize=7,
        facecolor="#21262d",
        edgecolor="#30363d",
        labelcolor="white",
    )


def visualize_memory_comparison(
    seq_lengths: list[int] | None = None,
    tile_size: int = 64,
    save_path: str | None = None,
    show: bool = True,
) -> plt.Figure:
    """
    Plot peak memory usage vs sequence length for naive vs flash attention.

    Args:
        seq_lengths: List of sequence lengths to compare
        tile_size:   Flash attention tile size
        save_path:   If provided, save figure to this path
        show:        If True, call plt.show()

    Returns:
        matplotlib Figure object
    """
    if seq_lengths is None:
        seq_lengths = [64, 128, 256, 512, 1024]

    naive_mem_kb = [s * s * 4 / 1024 for s in seq_lengths]
    flash_mem_kb = [tile_size * tile_size * 4 / 1024 for _ in seq_lengths]

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#161b22")

    ax.plot(seq_lengths, naive_mem_kb, "o-", color="#f85149", label="Naive Attention O(N²)", linewidth=2)
    ax.plot(seq_lengths, flash_mem_kb, "s--", color="#3fb950", label=f"Flash Attention O(tile²), tile={tile_size}", linewidth=2)

    ax.set_xlabel("Sequence Length", color="#8b949e", fontsize=11)
    ax.set_ylabel("Peak Attention Matrix Memory (KB)", color="#8b949e", fontsize=11)
    ax.set_title(
        "Peak Memory: Naive Attention vs Flash Attention",
        color="white", fontsize=13, fontweight="bold",
    )
    ax.legend(facecolor="#21262d", edgecolor="#30363d", labelcolor="white")
    ax.tick_params(colors="#8b949e")
    ax.set_yscale("log")
    ax.grid(True, color="#21262d", alpha=0.5)

    for spine in ax.spines.values():
        spine.set_edgecolor("#30363d")

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    if show:
        plt.show()

    return fig
