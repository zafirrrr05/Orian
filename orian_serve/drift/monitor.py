"""
monitor.py — Background drift monitoring daemon.

Runs as a background thread, collecting input token distributions and
output confidence scores in a rolling window, then computing drift
statistics on a configurable interval.
"""

import threading
import time
import numpy as np
from collections import deque
from orian_serve.drift.concept_drift import CovariateShift, ConceptDrift, FeatureDrift, DriftResult
from orian_serve.drift.alert import AlertEmitter


class DriftMonitor:
    """
    Background thread that watches for statistical drift in LLM inputs/outputs.

    Usage:
        monitor = DriftMonitor()
        monitor.start()
        monitor.record_request(token_ids=[1, 42, 7], confidence=0.91)
        monitor.stop()
        report = monitor.get_latest_results()
    """

    def __init__(
        self,
        window_size: int = 200,
        check_interval_seconds: float = 30.0,
        alert_emitter: AlertEmitter | None = None,
    ) -> None:
        self.window_size = window_size
        self.check_interval = check_interval_seconds
        self._alert = alert_emitter or AlertEmitter()

        self._token_window: deque[list[int]] = deque(maxlen=window_size)
        self._confidence_window: deque[float] = deque(maxlen=window_size)
        self._baseline_tokens: np.ndarray | None = None
        self._baseline_confidence: np.ndarray | None = None

        self._covariate_detector = CovariateShift()
        self._concept_detector = ConceptDrift()
        self._feature_detector = FeatureDrift()

        self._latest_results: list[DriftResult] = []
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._check_count = 0

    def start(self) -> None:
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._monitor_loop,
            daemon=True,
            name="orian-drift-monitor",
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5.0)

    def record_request(
        self,
        token_ids: list[int],
        confidence: float | None = None,
    ) -> None:
        """
        Record an incoming request for drift tracking.

        Args:
            token_ids:  Token IDs of the prompt
            confidence: Model output confidence score (0-1), if available
        """
        with self._lock:
            self._token_window.append(token_ids)
            if confidence is not None:
                self._confidence_window.append(confidence)

    def _monitor_loop(self) -> None:
        while not self._stop_event.is_set():
            time.sleep(self.check_interval)
            self._run_checks()

    def _run_checks(self) -> None:
        with self._lock:
            if len(self._token_window) < 20:
                return

            all_tokens = np.array([tid for seq in self._token_window for tid in seq], dtype=np.float32)
            confidences = np.array(list(self._confidence_window), dtype=np.float32) if self._confidence_window else None

            # Set baseline on first run
            if self._baseline_tokens is None:
                self._baseline_tokens = all_tokens.copy()
                if confidences is not None and len(confidences) > 0:
                    self._baseline_confidence = confidences.copy()
                return

            results: list[DriftResult] = []

            # Covariate shift on token IDs
            baseline_hist, bins = np.histogram(self._baseline_tokens, bins=20, density=True)
            current_hist, _ = np.histogram(all_tokens, bins=bins, density=True)
            baseline_hist = baseline_hist / (baseline_hist.sum() + 1e-10)
            current_hist = current_hist / (current_hist.sum() + 1e-10)
            results.append(self._covariate_detector.detect(baseline_hist, current_hist))

            # Concept drift on confidence scores
            if confidences is not None and len(confidences) > 5 and self._baseline_confidence is not None:
                results.append(self._concept_detector.detect(self._baseline_confidence, confidences))

            # Feature (token distribution) drift
            results.append(self._feature_detector.detect(self._baseline_tokens, all_tokens))

            self._latest_results = results
            self._check_count += 1

            # Emit alerts for detected drift
            for result in results:
                if result.detected:
                    self._alert.emit(
                        drift_type=result.drift_type.value,
                        severity=result.severity,
                        metrics={result.metric_name: result.metric_value},
                    )

    def get_latest_results(self) -> list[DriftResult]:
        with self._lock:
            return list(self._latest_results)

    def get_status(self) -> str:
        """Return 'ok', 'warning', or 'critical' based on latest results."""
        with self._lock:
            if not self._latest_results:
                return "ok"
            severities = [r.severity for r in self._latest_results if r.detected]
            if "critical" in severities:
                return "critical"
            if "warning" in severities:
                return "warning"
            return "ok"

    @property
    def check_count(self) -> int:
        return self._check_count
