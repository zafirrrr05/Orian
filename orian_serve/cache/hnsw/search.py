"""
search.py — Greedy approximate nearest-neighbour search in the HNSW graph.

Search algorithm (Algorithm 5 in Malkov & Yashunin, 2018):
  1. Start at the entry point of the top layer
  2. Greedily move to the nearest neighbor until no improvement
  3. Descend to the next layer, using current position as entry point
  4. At layer 0, use a larger candidate set (ef) for better recall

The ef (exploration factor) parameter controls the recall/speed tradeoff:
  - Higher ef → better recall, slower query
  - ef=50 is a good default for high-recall use cases
"""

import numpy as np
import heapq


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """
    Cosine distance between two unit-normalised vectors.

    For normalised vectors, cosine distance = 1 - cosine_similarity.
    We use distance (not similarity) so that smaller = better,
    which works naturally with min-heaps.
    """
    dot = float(np.dot(a, b))
    return 1.0 - dot


def _euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
    """L2 (Euclidean) distance."""
    return float(np.linalg.norm(a - b))


def greedy_search_layer(
    query: np.ndarray,
    entry_node: int,
    vectors: dict[int, np.ndarray],
    layer: "HNSWLayer",
    ef: int = 1,
) -> list[tuple[float, int]]:
    """
    Greedy best-first search within a single HNSW layer.

    Maintains two structures:
      - candidates: min-heap of (distance, node_id) to explore
      - found:      max-heap of (distance, node_id) — the ef best found

    Args:
        query:      Query vector (should be unit-normalised)
        entry_node: Node ID to start search from
        vectors:    Dict mapping node_id → vector
        layer:      The HNSW layer to search in
        ef:         Number of candidates to track (ef=1 for upper layers)

    Returns:
        List of (distance, node_id) sorted by distance ascending,
        up to ef results.
    """
    entry_vec = vectors[entry_node]
    d_entry = _cosine_distance(query, entry_vec)

    visited: set[int] = {entry_node}
    # candidates: min-heap (pop closest first)
    candidates: list[tuple[float, int]] = [(d_entry, entry_node)]
    # found: max-heap stored as negated distances (pop farthest first)
    found: list[tuple[float, int]] = [(-d_entry, entry_node)]

    while candidates:
        dist_c, node_c = heapq.heappop(candidates)

        # If closest candidate is farther than worst in found set, stop
        worst_dist = -found[0][0] if found else float("inf")
        if dist_c > worst_dist:
            break

        for neighbor_id in layer.get_neighbors(node_c):
            if neighbor_id in visited:
                continue
            visited.add(neighbor_id)

            if neighbor_id not in vectors:
                continue

            d_neighbor = _cosine_distance(query, vectors[neighbor_id])
            worst_in_found = -found[0][0] if found else float("inf")

            if d_neighbor < worst_in_found or len(found) < ef:
                heapq.heappush(candidates, (d_neighbor, neighbor_id))
                heapq.heappush(found, (-d_neighbor, neighbor_id))
                if len(found) > ef:
                    heapq.heappop(found)  # remove farthest

    # Return sorted (distance, node_id) ascending
    return sorted(((-d, nid) for d, nid in found), key=lambda x: x[0])


def select_neighbors_heuristic(
    query: np.ndarray,
    candidates: list[tuple[float, int]],
    vectors: dict[int, np.ndarray],
    M: int,
) -> list[int]:
    """
    Select M diverse neighbors using the HNSW heuristic.

    The simple approach (take M nearest) tends to cluster all connections
    toward the same dense region. The heuristic ensures diversity:
    a candidate is accepted only if it is closer to the query than to
    any already-accepted neighbor.

    This produces better graph connectivity and higher recall.

    Args:
        query:      Query vector
        candidates: (distance, node_id) list sorted ascending
        vectors:    Node vector lookup
        M:          Maximum neighbors to select

    Returns:
        List of selected neighbor node IDs (length ≤ M)
    """
    selected: list[int] = []

    for dist_q, node_id in candidates:
        if len(selected) >= M:
            break

        node_vec = vectors[node_id]
        is_closer_to_query = True

        for sel_id in selected:
            sel_vec = vectors[sel_id]
            dist_to_sel = _cosine_distance(node_vec, sel_vec)
            if dist_to_sel < dist_q:
                # This candidate is closer to an existing neighbor than to
                # the query — it would create a redundant short-range link
                is_closer_to_query = False
                break

        if is_closer_to_query:
            selected.append(node_id)

    return selected
