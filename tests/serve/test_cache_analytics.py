"""test_cache_analytics.py — Tests for CacheAnalytics."""

from orian_serve.cache.analytics import CacheAnalytics


class TestCacheAnalytics:
    def test_initial_report_zeros(self):
        a = CacheAnalytics()
        r = a.report()
        assert r["l1"]["hits"] == 0
        assert r["l2"]["hits"] == 0
        assert r["combined"]["total_hits"] == 0

    def test_record_l1_hit(self):
        a = CacheAnalytics()
        a.record_l1_hit(latency_saved_ms=100.0)
        r = a.report()
        assert r["l1"]["hits"] == 1
        assert r["l1"]["latency_saved_ms"] == 100.0

    def test_record_l2_hit(self):
        a = CacheAnalytics()
        a.record_l2_hit(latency_saved_ms=200.0)
        r = a.report()
        assert r["l2"]["hits"] == 1
        assert r["l2"]["latency_saved_ms"] == 200.0

    def test_record_misses(self):
        a = CacheAnalytics()
        a.record_l1_miss()
        a.record_l2_miss()
        r = a.report()
        assert r["l1"]["misses"] == 1
        assert r["l2"]["misses"] == 1

    def test_hit_rate_correct(self):
        a = CacheAnalytics()
        a.record_l1_hit()
        a.record_l1_hit()
        a.record_l1_miss()
        r = a.report()
        assert abs(r["l1"]["hit_rate"] - 2 / 3) < 1e-4

    def test_combined_total_hits(self):
        a = CacheAnalytics()
        a.record_l1_hit()
        a.record_l2_hit()
        r = a.report()
        assert r["combined"]["total_hits"] == 2

    def test_latency_saved_accumulates(self):
        a = CacheAnalytics()
        a.record_l1_hit(latency_saved_ms=300.0)
        a.record_l2_hit(latency_saved_ms=400.0)
        r = a.report()
        assert abs(r["combined"]["total_latency_saved_ms"] - 700.0) < 1e-4

    def test_reset(self):
        a = CacheAnalytics()
        a.record_l1_hit()
        a.reset()
        r = a.report()
        assert r["l1"]["hits"] == 0
