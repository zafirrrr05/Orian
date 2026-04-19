"""
statistics.py — Statistical tests for drift detection.

Implements KL divergence, PSI, and K-S test from scratch using NumPy.
"""

import numpy as np


def kl_divergence(p: np.ndarray, q: np.ndarray, epsilon: float = 1e-10) -> float:
    """
    KL divergence D(P||Q) = sum(P * log(P/Q)).
    Both arrays must sum to 1 (probability distributions).
    epsilon prevents log(0).
    """
    p = np.asarray(p, dtype=np.float64) + epsilon
    q = np.asarray(q, dtype=np.float64) + epsilon
    p = p / p.sum()
    q = q / q.sum()
    return float(np.sum(p * np.log(p / q)))


def psi(baseline: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """
    Population Stability Index.

    PSI = sum((current% - baseline%) * ln(current% / baseline%))
    PSI < 0.1: stable. 0.1-0.2: minor shift. > 0.2: significant drift.
    """
    baseline = np.asarray(baseline, dtype=np.float64)
    current = np.asarray(current, dtype=np.float64)

    all_vals = np.concatenate([baseline, current])
    bin_edges = np.linspace(all_vals.min(), all_vals.max() + 1e-10, bins + 1)

    b_hist, _ = np.histogram(baseline, bins=bin_edges)
    c_hist, _ = np.histogram(current, bins=bin_edges)

    b_pct = b_hist / (b_hist.sum() + 1e-10)
    c_pct = c_hist / (c_hist.sum() + 1e-10)

    epsilon = 1e-6
    b_pct = np.where(b_pct == 0, epsilon, b_pct)
    c_pct = np.where(c_pct == 0, epsilon, c_pct)

    return float(np.sum((c_pct - b_pct) * np.log(c_pct / b_pct)))


def ks_test(baseline: np.ndarray, current: np.ndarray) -> tuple[float, float]:
    """
    Kolmogorov-Smirnov two-sample test.

    Returns (ks_statistic, p_value).
    ks_statistic: max difference between empirical CDFs (0-1)
    p_value: probability of observing this difference by chance
    """
    baseline = np.sort(np.asarray(baseline, dtype=np.float64))
    current = np.sort(np.asarray(current, dtype=np.float64))

    n1, n2 = len(baseline), len(current)
    if n1 == 0 or n2 == 0:
        return 0.0, 1.0

    all_vals = np.concatenate([baseline, current])
    all_vals = np.unique(all_vals)

    # Compute empirical CDFs at all unique values
    cdf1 = np.searchsorted(baseline, all_vals, side="right") / n1
    cdf2 = np.searchsorted(current, all_vals, side="right") / n2

    ks_stat = float(np.max(np.abs(cdf1 - cdf2)))

    # Approximate p-value using KS distribution
    en = np.sqrt(n1 * n2 / (n1 + n2))
    z = (en + 0.12 + 0.11 / en) * ks_stat
    p_value = float(2 * np.exp(-2 * z * z))
    p_value = min(1.0, max(0.0, p_value))

    return ks_stat, p_value
