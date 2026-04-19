"""test_hnsw.py — HNSW graph correctness and recall tests."""

import numpy as np
import pytest
from orian_serve.cache.hnsw.graph import HNSWGraph
from orian_serve.cache.hnsw.layer import HNSWLayer
from orian_serve.cache.hnsw.search import greedy_search_layer, _cosine_distance


class TestHNSWLayer:
    def test_add_node(self):
        layer = HNSWLayer(M=4)
        layer.add_node(0)
        assert layer.has_node(0)

    def test_set_neighbors_capped_at_M(self):
        layer = HNSWLayer(M=3)
        layer.add_node(0)
        layer.set_neighbors(0, [1, 2, 3, 4, 5])
        assert len(layer.get_neighbors(0)) == 3

    def test_get_neighbors_empty(self):
        layer = HNSWLayer(M=4)
        assert layer.get_neighbors(99) == []

    def test_bidirectional_edge(self):
        layer = HNSWLayer(M=4)
        layer.add_node(0)
        layer.add_node(1)
        layer.add_bidirectional_edge(0, 1)
        assert 1 in layer.get_neighbors(0)
        assert 0 in layer.get_neighbors(1)

    def test_n_nodes(self):
        layer = HNSWLayer(M=4)
        for i in range(5):
            layer.add_node(i)
        assert layer.n_nodes == 5


class TestCosineDistance:
    def test_identical_vectors_zero_distance(self):
        v = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        assert abs(_cosine_distance(v, v)) < 1e-6

    def test_orthogonal_vectors_distance_one(self):
        a = np.array([1.0, 0.0], dtype=np.float32)
        b = np.array([0.0, 1.0], dtype=np.float32)
        assert abs(_cosine_distance(a, b) - 1.0) < 1e-6

    def test_opposite_vectors_distance_two(self):
        a = np.array([1.0, 0.0], dtype=np.float32)
        b = np.array([-1.0, 0.0], dtype=np.float32)
        assert abs(_cosine_distance(a, b) - 2.0) < 1e-6


class TestHNSWGraph:
    def _build_graph(self, n: int = 100, dim: int = 32) -> tuple[HNSWGraph, np.ndarray]:
        rng = np.random.default_rng(42)
        data = rng.standard_normal((n, dim)).astype(np.float32)
        norms = np.linalg.norm(data, axis=1, keepdims=True)
        data /= np.where(norms > 0, norms, 1.0)
        graph = HNSWGraph(dim=dim, M=16, ef_construction=100, ef_search=50)
        for i, v in enumerate(data):
            graph.insert(v, node_id=i)
        return graph, data

    def test_n_nodes_after_insert(self):
        graph, _ = self._build_graph(50)
        assert graph.n_nodes == 50

    def test_search_returns_k_results(self):
        graph, data = self._build_graph(100)
        result = graph.search(data[0], k=10)
        assert len(result) == 10

    def test_search_returns_integers(self):
        graph, data = self._build_graph(50)
        result = graph.search(data[0], k=5)
        assert all(isinstance(r, int) for r in result)

    def test_nearest_neighbor_is_self(self):
        """The nearest neighbour of a vector in the graph should be itself."""
        graph, data = self._build_graph(100)
        result = graph.search(data[5], k=1)
        assert result[0] == 5

    def test_recall_at_10_above_threshold(self):
        """recall@10 vs brute force should be ≥ 0.7 on 200 points."""
        rng = np.random.default_rng(7)
        n, dim, k = 200, 32, 10
        data = rng.standard_normal((n, dim)).astype(np.float32)
        norms = np.linalg.norm(data, axis=1, keepdims=True)
        data /= np.where(norms > 0, norms, 1.0)

        graph = HNSWGraph(dim=dim, M=16, ef_construction=200, ef_search=100)
        for i, v in enumerate(data):
            graph.insert(v, node_id=i)

        recalls = []
        for qi in range(0, n, 5):
            q = data[qi]
            approx = set(graph.search(q, k=k))
            dists = np.linalg.norm(data - q, axis=1)
            exact = set(np.argsort(dists)[:k])
            recalls.append(len(approx & exact) / k)

        assert np.mean(recalls) >= 0.7

    def test_search_with_scores(self):
        graph, data = self._build_graph(50)
        results = graph.search_with_scores(data[0], k=5)
        assert len(results) == 5
        similarities = [s for s, _ in results]
        assert all(0.0 <= s <= 1.0 + 1e-6 for s in similarities)
        # Results should be sorted descending by similarity
        assert similarities == sorted(similarities, reverse=True)

    def test_empty_graph_returns_empty(self):
        graph = HNSWGraph(dim=32)
        result = graph.search(np.ones(32, dtype=np.float32), k=5)
        assert result == []
