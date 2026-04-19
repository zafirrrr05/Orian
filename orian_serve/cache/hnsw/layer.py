"""
layer.py — Layer data structure for the HNSW graph.

Each layer in HNSW is a navigable small-world graph:
  - Upper layers: sparse long-range connections for fast coarse navigation
  - Lower layers: dense short-range connections for fine-grained precision
  - Layer 0: contains all nodes, with the most connections

A node is inserted into layers 0..l where l is drawn from an exponential
distribution, so higher layers are exponentially sparser.
"""

import numpy as np


class HNSWLayer:
    """
    A single layer in the HNSW graph.

    Stores the adjacency list (neighbors) for each node at this layer.
    Node IDs are integers; neighbor lists are bounded by M (max connections).

    Usage:
        layer = HNSWLayer(M=16)
        layer.add_node(0)
        layer.set_neighbors(0, [1, 2, 3])
        neighbors = layer.get_neighbors(0)
    """

    def __init__(self, M: int = 16) -> None:
        """
        Args:
            M: Maximum number of bidirectional connections per node.
               M=16 is the default recommended in the HNSW paper.
        """
        self.M = M
        # node_id → list of neighbor node_ids
        self._neighbors: dict[int, list[int]] = {}

    def add_node(self, node_id: int) -> None:
        """Register a node with an empty neighbor list."""
        if node_id not in self._neighbors:
            self._neighbors[node_id] = []

    def set_neighbors(self, node_id: int, neighbors: list[int]) -> None:
        """
        Set the neighbor list for a node, capped at M.

        Args:
            node_id:   Node to update
            neighbors: New neighbor list (will be truncated to M)
        """
        self._neighbors[node_id] = neighbors[: self.M]

    def get_neighbors(self, node_id: int) -> list[int]:
        """
        Return neighbors of a node.

        Args:
            node_id: Node to query

        Returns:
            List of neighbor node IDs (empty if node not in this layer)
        """
        return self._neighbors.get(node_id, [])

    def has_node(self, node_id: int) -> bool:
        """Return True if the node exists in this layer."""
        return node_id in self._neighbors

    def add_bidirectional_edge(self, a: int, b: int) -> None:
        """
        Add a bidirectional edge between nodes a and b.

        Both nodes must already exist in this layer.
        Neighbor lists are trimmed to M after insertion.
        """
        if a not in self._neighbors:
            self._neighbors[a] = []
        if b not in self._neighbors:
            self._neighbors[b] = []

        if b not in self._neighbors[a]:
            self._neighbors[a].append(b)
            if len(self._neighbors[a]) > self.M:
                self._neighbors[a] = self._neighbors[a][: self.M]

        if a not in self._neighbors[b]:
            self._neighbors[b].append(a)
            if len(self._neighbors[b]) > self.M:
                self._neighbors[b] = self._neighbors[b][: self.M]

    @property
    def n_nodes(self) -> int:
        """Number of nodes in this layer."""
        return len(self._neighbors)

    @property
    def node_ids(self) -> list[int]:
        """List of all node IDs in this layer."""
        return list(self._neighbors.keys())
