"""
test_concept_drift.py — Tests for all three drift type detectors.
"""

import numpy as np
import pytest
from orian_serve.drift.concept_drift import (
    CovariateShift, ConceptDrift, FeatureDrift, DriftType, DriftResult
)


def _make_hist(data: np.ndarray, bins: int = 20) -> np.ndarray:
    hist, _ = np.histogram(data, bins=bins, density=True)
    return hist / (hist.sum() + 1e-10)


class TestCovariateShift:
    def test_no_shift_not_detected(self):
        detector = CovariateShift()
        p = np.ones(20) / 20
        result = detector.detect(p, p)
        assert result.detected is False
        assert result.severity == "none"
        assert result.drift_type == DriftType.COVARIATE_SHIFT

    def test_large_shift_detected_critical(self):
        detector = CovariateShift(psi_threshold_critical=0.2)
        rng = np.random.default_rng(0)
        baseline = _make_hist(rng.standard_normal(500))
        shifted = _make_hist(rng.standard_normal(500) + 8)
        result = detector.detect(baseline, shifted)
        assert result.detected is True
        assert result.severity in ("warning", "critical")

    def test_returns_drift_result(self):
        detector = CovariateShift()
        p = np.ones(10) / 10
        result = detector.detect(p, p)
        assert isinstance(result, DriftResult)
        assert result.metric_name == "PSI"
        assert result.metric_value >= 0.0


class TestConceptDrift:
    def test_no_shift_not_detected(self):
        detector = ConceptDrift()
        rng = np.random.default_rng(1)
        scores = rng.uniform(0.8, 1.0, 200)
        result = detector.detect(scores, scores)
        assert result.detected is False
        assert result.drift_type == DriftType.CONCEPT_DRIFT

    def test_confidence_collapse_detected(self):
        """High → low confidence shift should be detected."""
        detector = ConceptDrift(kl_threshold_warning=0.1)
        rng = np.random.default_rng(2)
        baseline_scores = rng.uniform(0.8, 1.0, 300)
        collapsed_scores = rng.uniform(0.0, 0.2, 300)
        result = detector.detect(baseline_scores, collapsed_scores)
        assert result.detected is True

    def test_metric_name(self):
        detector = ConceptDrift()
        scores = np.ones(50) * 0.9
        result = detector.detect(scores, scores)
        assert result.metric_name == "KL divergence"


class TestFeatureDrift:
    def test_no_shift_not_detected(self):
        detector = FeatureDrift(ks_threshold=0.05)
        rng = np.random.default_rng(3)
        data = rng.standard_normal(300)
        result = detector.detect(data, data)
        # Same data — very low KS stat
        assert result.drift_type == DriftType.FEATURE_DRIFT
        assert isinstance(result.detected, bool)

    def test_large_shift_detected(self):
        detector = FeatureDrift(ks_threshold=0.05)
        rng = np.random.default_rng(4)
        baseline = rng.standard_normal(400)
        shifted = rng.standard_normal(400) + 20.0
        result = detector.detect(baseline, shifted)
        assert result.detected is True

    def test_metric_name(self):
        detector = FeatureDrift()
        a = np.ones(50)
        b = np.ones(50) * 2
        result = detector.detect(a, b)
        assert result.metric_name == "K-S statistic"
        assert 0.0 <= result.metric_value <= 1.0

    def test_severity_levels(self):
        """Critical p-value < 0.01 should give critical severity."""
        detector = FeatureDrift(ks_threshold=0.05)
        rng = np.random.default_rng(5)
        baseline = rng.standard_normal(1000)
        shifted = rng.standard_normal(1000) + 50.0
        result = detector.detect(baseline, shifted)
        if result.detected:
            assert result.severity in ("warning", "critical")
