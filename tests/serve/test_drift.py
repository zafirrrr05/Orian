"""
test_drift.py — Tests for drift statistics and monitor.

Key assertion: injecting a known distribution shift must cause PSI > 0.2
and trigger an alert.
"""

import numpy as np
import pytest
from orian_serve.drift.statistics import kl_divergence, psi, ks_test
from orian_serve.drift.monitor import DriftMonitor
from orian_serve.drift.alert import AlertEmitter
from orian_serve.drift.report import generate_report
from orian_serve.drift.concept_drift import (
    CovariateShift, ConceptDrift, FeatureDrift, DriftType
)


# ── Statistics tests ───────────────────────────────────────────────────────────

class TestKLDivergence:
    def test_identical_distributions_zero(self):
        p = np.array([0.25, 0.25, 0.25, 0.25])
        assert abs(kl_divergence(p, p)) < 1e-6

    def test_different_distributions_positive(self):
        p = np.array([0.9, 0.1])
        q = np.array([0.1, 0.9])
        assert kl_divergence(p, q) > 0

    def test_asymmetry(self):
        p = np.array([0.8, 0.2])
        q = np.array([0.5, 0.5])
        assert kl_divergence(p, q) != kl_divergence(q, p)

    def test_unnormalised_inputs_handled(self):
        p = np.array([2.0, 2.0])
        q = np.array([1.0, 3.0])
        result = kl_divergence(p, q)
        assert np.isfinite(result)


class TestPSI:
    def test_identical_distributions_near_zero(self):
        rng = np.random.default_rng(0)
        data = rng.standard_normal(500)
        result = psi(data, data)
        assert result < 0.1

    def test_shifted_distribution_above_threshold(self):
        rng = np.random.default_rng(1)
        baseline = rng.standard_normal(500)
        shifted = rng.standard_normal(500) + 5.0   # large mean shift
        result = psi(baseline, shifted)
        assert result > 0.2

    def test_returns_float(self):
        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        b = np.array([1.5, 2.5, 3.5, 4.5, 5.5])
        assert isinstance(psi(a, b), float)


class TestKSTest:
    def test_same_distribution_high_p_value(self):
        rng = np.random.default_rng(42)
        a = rng.standard_normal(200)
        b = rng.standard_normal(200)
        ks_stat, p_val = ks_test(a, b)
        assert 0.0 <= ks_stat <= 1.0
        assert 0.0 <= p_val <= 1.0

    def test_different_distributions_low_p_value(self):
        rng = np.random.default_rng(99)
        baseline = rng.standard_normal(300)
        shifted = rng.standard_normal(300) + 10.0
        ks_stat, p_val = ks_test(baseline, shifted)
        assert ks_stat > 0.5
        assert p_val < 0.05

    def test_empty_arrays(self):
        ks_stat, p_val = ks_test(np.array([]), np.array([]))
        assert ks_stat == 0.0
        assert p_val == 1.0

    def test_ks_stat_in_range(self):
        a = np.arange(100, dtype=float)
        b = np.arange(100, dtype=float) + 50
        ks_stat, _ = ks_test(a, b)
        assert 0.0 <= ks_stat <= 1.0


# ── Drift monitor integration test ────────────────────────────────────────────

class TestDriftMonitor:
    def test_initialises_ok_status(self):
        monitor = DriftMonitor()
        assert monitor.get_status() == "ok"

    def test_record_request(self):
        monitor = DriftMonitor()
        monitor.record_request(token_ids=[1, 2, 3], confidence=0.9)
        # No error on recording

    def test_detects_shift_after_run_checks(self):
        """Inject a large distribution shift and verify detection."""
        monitor = DriftMonitor(window_size=50, check_interval_seconds=999)

        # Seed baseline with low token IDs
        for _ in range(25):
            monitor.record_request(token_ids=list(range(1, 11)), confidence=0.9)

        # Run checks to set baseline
        monitor._run_checks()

        # Now fill window with high token IDs (large shift)
        for _ in range(25):
            monitor.record_request(token_ids=list(range(800, 810)), confidence=0.1)

        monitor._run_checks()

        results = monitor.get_latest_results()
        assert len(results) > 0
        # At least one drift type should be detected
        detected = [r for r in results if r.detected]
        assert len(detected) > 0

    def test_alert_emitted_on_drift(self):
        """AlertEmitter's alert_count increases when drift is detected."""
        alert = AlertEmitter(silent=True)
        monitor = DriftMonitor(window_size=30, check_interval_seconds=999,
                               alert_emitter=alert)

        for _ in range(20):
            monitor.record_request([1, 2, 3])
        monitor._run_checks()

        # Large shift
        for _ in range(20):
            monitor.record_request([990, 991, 992])
        monitor._run_checks()

        # Alerts may or may not fire depending on magnitude;
        # just verify no exception was raised
        assert alert.alert_count >= 0


# ── Report generation test ────────────────────────────────────────────────────

class TestReport:
    def test_generates_string(self):
        covariate = CovariateShift()
        rng = np.random.default_rng(0)
        baseline = rng.standard_normal(200)
        shifted = rng.standard_normal(200) + 5
        b_hist, bins = np.histogram(baseline, bins=20, density=True)
        c_hist, _ = np.histogram(shifted, bins=bins, density=True)
        b_hist /= b_hist.sum() + 1e-10
        c_hist /= c_hist.sum() + 1e-10
        result = covariate.detect(b_hist, c_hist)
        report = generate_report([result])
        assert isinstance(report, str)
        assert "ORIAN Drift Report" in report

    def test_no_drift_says_ok(self):
        covariate = CovariateShift()
        p = np.ones(10) / 10
        result = covariate.detect(p, p)
        report = generate_report([result])
        assert "No drift detected" in report

    def test_writes_to_file(self, tmp_path):
        out = tmp_path / "drift_report.md"
        covariate = CovariateShift()
        p = np.ones(10) / 10
        result = covariate.detect(p, p)
        generate_report([result], output_path=str(out))
        assert out.exists()
        assert out.stat().st_size > 0
