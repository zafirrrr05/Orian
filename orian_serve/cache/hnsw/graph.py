"""
graph.py — HNSW graph: insertion and k-NN search.

Implements the full HNSW algorithm from:
  "Efficient and robust approximate nearest neighbor search using
   Hierarchical Navigable Small World graphs"
  Malkov & Yashunin, IEEE TPAMI 2018
  https://arxiv.org/abs/1603.09320

The graph consists of L layers. Each node exists in layers 0..l where l
is drawn from a log-uniform distribution. Upper layers are sparse (fast
coarse navigation); layer 0 is dense (precise fine search).

Insert: O(log N) expected
Search: O(log N) expected with controllable recall/speed tradeoff
"""

import numpy as np
import math
from orian_serve.cache.hnsw.layer import HNSWLayer
from orian_serve.cache.hnsw.search import (
    greedy_search_layer,
    select_neighbors_heuristic,
)


class HNSWGraph:
    """
    Hierarchical Navigable Small World graph for approximate nearest-neighbour search.

    Usage:
        graph = HNSWGraph(dim=128, M=16, ef_construction=200)

        # Insert vectors
        for i, vec in enumerate(my_vectors):
            graph.insert(vec, node_id=i)

        # Query
        neighbor_ids = graph.search(query_vec, k=10)

    Parameters:
        dim:              Vector dimensionality
        M:                Max connections per node per layer (default 16)
        ef_construction:  Exploration factor during insertion (default 200)
                          Higher = better graph quality, slower inserts
        ef_search:        Exploration factor during search (default 50)
                          Higher = better recall, slower queries
    """

    def __init__(
        self,
        dim: int,
        M: int = 16,
        ef_construction: int = 200,
        ef_search: int = 50,
    ) -> None:
        self.dim = dim
        self.M = M
        self.M0 = 2 * M          # Layer 0 has 2× connections (HNSW paper §4.1)
        self.ef_construction = ef_construction
        self.ef_search = ef_search

        # Normalisation factor for layer assignment (HNSW paper §4)
        self._ml = 1.0 / math.log(M) if M > 1 else 1.0

        self._layers: list[HNSWLayer] = []   # layers[0] = bottom, layers[-1] = top
        self._vectors: dict[int, np.ndarray] = {}   # node_id → unit-normalised vector
        self._entry_point: int | None = None         # current top-layer entry node
        self._max_layer: int = -1                    # index of the highest layer
        self._n_nodes: int = 0

    # ── Public API ─────────────────────────────────────────────────────────────

    def insert(self, vector: np.ndarray, node_id: int | None = None) -> int:
        """
        Insert a vector into the graph.

        Args:
            vector:  1-D float32 array of length self.dim
            node_id: Optional explicit node ID. If None, auto-assigned.

        Returns:
            Assigned node ID
        """
        if node_id is None:
            node_id = self._n_nodes

        # Unit-normalise for cosine similarity
        vec = vector.astype(np.float32)
        norm = np.linalg.norm(vec)
        if norm > 1e-10:
            vec = vec / norm

        self._vectors[node_id] = vec

        # Draw insertion layer from exponential distribution
        insert_layer = self._random_layer()
        self._n_nodes += 1

        # Initialise layers if needed
        while len(self._layers) <= insert_layer:
            m = self.M0 if len(self._layers) == 0 else self.M
            self._layers.append(HNSWLayer(M=m))

        # Register node in all layers 0..insert_layer
        for lc in range(insert_layer + 1):
            self._layers[lc].add_node(node_id)

        # First node — just set as entry point
        if self._entry_point is None:
            self._entry_point = node_id
            self._max_layer = insert_layer
            return node_id

        # ── HNSW insertion algorithm (Algorithm 1 in the paper) ────────────

        current_ep = self._entry_point
        top = self._max_layer

        # Phase 1: Traverse upper layers (above insert_layer) greedily (ef=1)
        for lc in range(top, insert_layer, -1):
            if lc >= len(self._layers):
                continue
            results = greedy_search_layer(
                query=vec,
                entry_node=current_ep,
                vectors=self._vectors,
                layer=self._layers[lc],
                ef=1,
            )
            if results:
                current_ep = results[0][1]

        # Phase 2: Insert into layers insert_layer..0 with neighbor selection
        for lc in range(min(insert_layer, top), -1, -1):
            if lc >= len(self._layers):
                continue

            layer = self._layers[lc]
            M_lc = self.M0 if lc == 0 else self.M

            # Find ef_construction nearest candidates at this layer
            candidates = greedy_search_layer(
                query=vec,
                entry_node=current_ep,
                vectors=self._vectors,
                layer=layer,
                ef=self.ef_construction,
            )

            # Select M diverse neighbors using the heuristic
            neighbors = select_neighbors_heuristic(
                query=vec,
                candidates=candidates,
                vectors=self._vectors,
                M=M_lc,
            )

            # Connect new node ↔ selected neighbors
            layer.set_neighbors(node_id, neighbors)
            for neighbor_id in neighbors:
                layer.add_bidirectional_edge(node_id, neighbor_id)

            # Update entry point for next layer
            if candidates:
                current_ep = candidates[0][1]

        # Update entry point if new node resides in a higher layer
        if insert_layer > self._max_layer:
            self._entry_point = node_id
            self._max_layer = insert_layer

        return node_id

    def search(self, query: np.ndarray, k: int = 10) -> list[int]:
        """
        Find the k approximate nearest neighbours of a query vector.

        Args:
            query: Query vector (will be unit-normalised internally)
            k:     Number of nearest neighbours to return

        Returns:
            List of node IDs sorted by distance ascending (nearest first)
        """
        if self._entry_point is None or not self._vectors:
            return []

        vec = query.astype(np.float32)
        norm = np.linalg.norm(vec)
        if norm > 1e-10:
            vec = vec / norm

        current_ep = self._entry_point
        top = self._max_layer

        # Phase 1: Traverse upper layers greedily (ef=1)
        for lc in range(top, 0, -1):
            if lc >= len(self._layers):
                continue
            results = greedy_search_layer(
                query=vec,
                entry_node=current_ep,
                vectors=self._vectors,
                layer=self._layers[lc],
                ef=1,
            )
            if results:
                current_ep = results[0][1]

        # Phase 2: Search layer 0 with ef_search candidates
        if len(self._layers) == 0:
            return []

        candidates = greedy_search_layer(
            query=vec,
            entry_node=current_ep,
            vectors=self._vectors,
            layer=self._layers[0],
            ef=max(self.ef_search, k),
        )

        return [node_id for _, node_id in candidates[:k]]

    def search_with_scores(
        self, query: np.ndarray, k: int = 10
    ) -> list[tuple[float, int]]:
        """
        Like search(), but returns (similarity_score, node_id) pairs.

        Similarity = 1 - cosine_distance, so 1.0 = identical vectors.

        Args:
            query: Query vector
            k:     Number of results

        Returns:
            List of (similarity, node_id) sorted by similarity descending
        """
        if self._entry_point is None:
            return []

        vec = query.astype(np.float32)
        norm = np.linalg.norm(vec)
        if norm > 1e-10:
            vec = vec / norm

        current_ep = self._entry_point
        for lc in range(self._max_layer, 0, -1):
            if lc >= len(self._layers):
                continue
            results = greedy_search_layer(vec, current_ep, self._vectors,
                                          self._layers[lc], ef=1)
            if results:
                current_ep = results[0][1]

        candidates = greedy_search_layer(
            vec, current_ep, self._vectors, self._layers[0],
            ef=max(self.ef_search, k)
        )

        return [(1.0 - dist, nid) for dist, nid in candidates[:k]]

    # ── Internal ───────────────────────────────────────────────────────────────

    def _random_layer(self) -> int:
        """
        Draw the insertion layer from the exponential distribution.

        P(layer = l) ∝ (1/M)^l, so higher layers are exponentially rarer.
        The mL factor normalises so the expected max layer ≈ log_M(N).
        """
        return int(-math.log(max(np.random.uniform(), 1e-10)) * self._ml)

    @property
    def n_nodes(self) -> int:
        return self._n_nodes

    @property
    def n_layers(self) -> int:
        return len(self._layers)

    def __repr__(self) -> str:
        return (
            f"HNSWGraph(n_nodes={self.n_nodes}, n_layers={self.n_layers}, "
            f"M={self.M}, ef_search={self.ef_search})"
        )
