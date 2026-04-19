"""
concept_drift.py — Drift type definitions and detection functions.

Three drift types:
  1. CovariateShift  — P(X) changes, P(Y|X) stable
  2. ConceptDrift    — P(Y|X) changes (model outputs become wrong)
  3. FeatureDrift    — specific input features shift (new terminology)
"""

from dataclasses import dataclass
from enum import Enum
import numpy as np


class DriftType(Enum):
    COVARIATE_SHIFT = "covariate_shift"
    CONCEPT_DRIFT = "concept_drift"
    FEATURE_DRIFT = "feature_drift"


@dataclass
class DriftResult:
    """Result of a drift detection test."""
    drift_type: DriftType
    detected: bool
    severity: str          # "none", "warning", "critical"
    metric_name: str
    metric_value: float
    threshold: float
    description: str


@dataclass
class CovariateShift:
    """
    Covariate shift: input distribution P(X) has changed.

    Detected via PSI (Population Stability Index) on input token distributions.
    PSI < 0.1: no shift. PSI 0.1-0.2: minor. PSI > 0.2: significant.
    """
    psi_threshold_warning: float = 0.1
    psi_threshold_critical: float = 0.2

    def detect(self, baseline_dist: np.ndarray, current_dist: np.ndarray) -> DriftResult:
        from orian_serve.drift.statistics import psi
        psi_val = psi(baseline_dist, current_dist)
        if psi_val >= self.psi_threshold_critical:
            detected, severity = True, "critical"
        elif psi_val >= self.psi_threshold_warning:
            detected, severity = True, "warning"
        else:
            detected, severity = False, "none"
        return DriftResult(
            drift_type=DriftType.COVARIATE_SHIFT,
            detected=detected,
            severity=severity,
            metric_name="PSI",
            metric_value=psi_val,
            threshold=self.psi_threshold_critical,
            description=f"Input distribution PSI={psi_val:.4f}",
        )


@dataclass
class ConceptDrift:
    """
    Concept drift: model output confidence has shifted.

    Detected via KL divergence on output confidence score distributions.
    KL > 0.5 triggers a warning.
    """
    kl_threshold_warning: float = 0.3
    kl_threshold_critical: float = 0.5

    def detect(self, baseline_scores: np.ndarray, current_scores: np.ndarray) -> DriftResult:
        from orian_serve.drift.statistics import kl_divergence
        baseline_hist, _ = np.histogram(baseline_scores, bins=20, range=(0, 1), density=True)
        current_hist, _ = np.histogram(current_scores, bins=20, range=(0, 1), density=True)
        baseline_hist = baseline_hist / (baseline_hist.sum() + 1e-10)
        current_hist = current_hist / (current_hist.sum() + 1e-10)
        kl_val = kl_divergence(baseline_hist, current_hist)
        if kl_val >= self.kl_threshold_critical:
            detected, severity = True, "critical"
        elif kl_val >= self.kl_threshold_warning:
            detected, severity = True, "warning"
        else:
            detected, severity = False, "none"
        return DriftResult(
            drift_type=DriftType.CONCEPT_DRIFT,
            detected=detected,
            severity=severity,
            metric_name="KL divergence",
            metric_value=kl_val,
            threshold=self.kl_threshold_critical,
            description=f"Output confidence KL={kl_val:.4f}",
        )


@dataclass
class FeatureDrift:
    """
    Feature drift: specific input token distributions have shifted.

    Detected via K-S test on the distribution of input token IDs.
    """
    ks_threshold: float = 0.05

    def detect(self, baseline_tokens: np.ndarray, current_tokens: np.ndarray) -> DriftResult:
        from orian_serve.drift.statistics import ks_test
        ks_stat, p_value = ks_test(baseline_tokens, current_tokens)
        detected = p_value < self.ks_threshold
        severity = "critical" if p_value < 0.01 else ("warning" if detected else "none")
        return DriftResult(
            drift_type=DriftType.FEATURE_DRIFT,
            detected=detected,
            severity=severity,
            metric_name="K-S statistic",
            metric_value=ks_stat,
            threshold=self.ks_threshold,
            description=f"Feature K-S stat={ks_stat:.4f}, p={p_value:.4f}",
        )
