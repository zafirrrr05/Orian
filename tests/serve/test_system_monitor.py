"""test_system_monitor.py — Tests for the adaptive system monitor."""

import time
import pytest
from unittest.mock import patch
from orian_serve.rate_limiter.priority_lanes import PriorityLanes
from orian_serve.rate_limiter.system_monitor import SystemMonitor


class TestSystemMonitor:
    def test_get_metrics_returns_dict(self):
        lanes = PriorityLanes()
        monitor = SystemMonitor(lanes)
        metrics = monitor.get_metrics()
        assert "cpu_pct" in metrics
        assert "ram_pct" in metrics
        assert "is_tightened" in metrics

    def test_starts_and_stops(self):
        lanes = PriorityLanes()
        monitor = SystemMonitor(lanes, poll_interval=0.05)
        monitor.start()
        time.sleep(0.1)
        monitor.stop()

    def test_tightens_when_cpu_high(self):
        lanes = PriorityLanes(base_capacity=100, base_refill_rate=10)
        monitor = SystemMonitor(
            lanes,
            poll_interval=0.05,
            high_cpu_pct=10.0,   # very low threshold to trigger easily
            low_cpu_pct=5.0,
        )
        original_rate = lanes._standard.refill_rate

        with patch("psutil.cpu_percent", return_value=95.0), \
             patch("psutil.virtual_memory") as mock_mem:
            mock_mem.return_value.percent = 30.0
            monitor.start()
            time.sleep(0.2)
            monitor.stop()

        assert monitor._tighten_count >= 1
        assert lanes._standard.refill_rate < original_rate

    def test_relaxes_after_tighten(self):
        lanes = PriorityLanes(base_capacity=100, base_refill_rate=10)
        monitor = SystemMonitor(
            lanes,
            poll_interval=0.05,
            high_cpu_pct=10.0,
            low_cpu_pct=5.0,
        )

        call_count = [0]

        def mock_cpu():
            call_count[0] += 1
            # High for first 2 calls, then low
            return 95.0 if call_count[0] <= 2 else 1.0

        with patch("psutil.cpu_percent", side_effect=mock_cpu), \
             patch("psutil.virtual_memory") as mock_mem:
            mock_mem.return_value.percent = 30.0
            monitor.start()
            time.sleep(0.4)
            monitor.stop()

        assert monitor._relax_count >= 1
