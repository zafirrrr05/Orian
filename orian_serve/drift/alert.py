"""
alert.py — Drift alert emitter.

Emits alerts via: stderr log, optional webhook POST, optional file log.
"""

import sys
import json
import time
import threading

try:
    import httpx
    _HTTPX_AVAILABLE = True
except ImportError:
    _HTTPX_AVAILABLE = False


class AlertEmitter:
    """
    Emits drift alerts through configured channels.

    Usage:
        emitter = AlertEmitter(webhook_url="https://hooks.example.com/drift")
        emitter.emit("covariate_shift", "warning", {"PSI": 0.23})
    """

    def __init__(
        self,
        webhook_url: str | None = None,
        log_file: str | None = None,
        silent: bool = False,
    ) -> None:
        self.webhook_url = webhook_url
        self.log_file = log_file
        self.silent = silent
        self._lock = threading.Lock()
        self._alert_count = 0

    def emit(
        self,
        drift_type: str,
        severity: str,
        metrics: dict,
    ) -> None:
        """
        Emit a drift alert through all configured channels.

        Args:
            drift_type: 'covariate_shift', 'concept_drift', or 'feature_drift'
            severity:   'warning' or 'critical'
            metrics:    Dict of metric_name → value
        """
        payload = {
            "timestamp": time.time(),
            "drift_type": drift_type,
            "severity": severity,
            "metrics": metrics,
        }

        with self._lock:
            self._alert_count += 1

        if not self.silent:
            self._log_stderr(payload)

        if self.log_file:
            self._log_file(payload)

        if self.webhook_url:
            threading.Thread(
                target=self._post_webhook,
                args=(payload,),
                daemon=True,
            ).start()

    def _log_stderr(self, payload: dict) -> None:
        ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(payload["timestamp"]))
        sev = payload["severity"].upper()
        dtype = payload["drift_type"]
        metrics_str = ", ".join(f"{k}={v:.4f}" for k, v in payload["metrics"].items())
        print(
            f"[orian-drift] [{ts}] {sev} — {dtype}: {metrics_str}",
            file=sys.stderr,
        )

    def _log_file(self, payload: dict) -> None:
        try:
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(payload) + "\n")
        except Exception as e:
            print(f"[orian-drift] Failed to write log file: {e}", file=sys.stderr)

    def _post_webhook(self, payload: dict) -> None:
        if not _HTTPX_AVAILABLE:
            print("[orian-drift] httpx not installed; webhook skipped", file=sys.stderr)
            return
        try:
            with httpx.Client(timeout=5.0) as client:
                client.post(self.webhook_url, json=payload)
        except Exception as e:
            print(f"[orian-drift] Webhook POST failed: {e}", file=sys.stderr)

    @property
    def alert_count(self) -> int:
        return self._alert_count
