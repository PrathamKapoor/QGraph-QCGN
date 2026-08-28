"""Topology feature extractor tests on tiny hand-constructed graphs (Phase C/D contract).

Hand-checks (path A-B-C): degrees A=1, B=2, C=1; normalized [0.5, 1.0, 0.5].
"""

from __future__ import annotations

import pytest
import torch

from qgraph.data.topology import (
    KNOWN_TOPOLOGY_FEATURES,
    describe_topology_statistics,
    extract_topology_features,
    resolve_topology_features,
)
from qgraph.errors import UnknownComponentError


def _edge_index(pairs, n):
    rows, cols = [], []
    for u, v in pairs:
        rows += [u, v]      # both-directions storage convention
        cols += [v, u]
    return torch.tensor([rows, cols], dtype=torch.long), n


def test_path_graph_degrees_and_normalization():
    ei, n = _edge_index([(0, 1), (1, 2)], 3)
    t = extract_topology_features(ei, n)
    assert t.shape == (3, 2)
    assert t.dtype == torch.float32
    assert t[:, 0].tolist() == [1.0, 2.0, 1.0]
    assert torch.allclose(t[:, 1], torch.tensor([0.5, 1.0, 0.5]))


def test_isolated_node():
    ei, n = _edge_index([(0, 1)], 3)   # node 2 isolated
    t = extract_topology_features(ei, n)
    assert t[:, 0].tolist() == [1.0, 1.0, 0.0]
    assert t[:, 1].tolist() == [1.0, 1.0, 0.0]


def test_triangle_uniform_degree_and_clustering():
    ei, n = _edge_index([(0, 1), (1, 2), (0, 2)], 3)
    t = extract_topology_features(ei, n)
    assert t[:, 0].tolist() == [2.0, 2.0, 2.0]
    assert torch.allclose(t[:, 1], torch.ones(3))
    tc = extract_topology_features(ei, n, features=["clustering"])
    # every node's neighbors are connected: clustering = 1
    assert torch.allclose(tc[:, 0], torch.ones(3))


def test_star_centered_asymmetric_degrees():
    star = [(3, i) for i in range(3)]          # hub=3, leaves 0,1,2
    ei, n = _edge_index(star, 4)
    t = extract_topology_features(ei, n)
    assert t[:, 0].tolist() == [1.0, 1.0, 1.0, 3.0]
    expected_norm = torch.tensor([1 / 3, 1 / 3, 1 / 3, 1.0])
    assert torch.allclose(t[:, 1], expected_norm)


def test_cycle_vs_path_structure_differs():
    cyc, n = _edge_index([(0, 1), (1, 2), (2, 0)], 3)
    tcp = extract_topology_features(cyc, n)
    assert tcp[:, 0].tolist() == [2.0, 2.0, 2.0]     # cycle: all degree 2
    pat, n2 = _edge_index([(0, 1), (1, 2)], 3)
    tpp = extract_topology_features(pat, n2)
    assert tpp[:, 0].tolist() == [1.0, 2.0, 1.0]     # path: asymmetric
    assert not torch.allclose(tcp[:, 0], tpp[:, 0])


def test_no_edges_all_zeros():
    ei = torch.zeros((2, 0), dtype=torch.long)
    t = extract_topology_features(ei, 4)
    assert t.shape == (4, 2)
    assert float(t.abs().sum()) == 0.0


def test_node_order_alignment_matches_bincount_reference():
    from qgraph.data.synthetic import make_synthetic_node_data

    data = make_synthetic_node_data(n_nodes=30, seed=9)
    ref = torch.bincount(data.edge_index[0], minlength=30).float()
    got = extract_topology_features(data.edge_index, 30)[:, 0]
    assert torch.equal(got, ref)


def test_unknown_feature_rejected_with_typed_error():
    with pytest.raises(UnknownComponentError):
        resolve_topology_features(["degree", "pagerank_bonus"])
    with pytest.raises(UnknownComponentError):
        extract_topology_features(torch.zeros((2, 0), dtype=torch.long), 2,
                                  features=["eigenvector_centrality"])


def test_stats_are_live_read():
    ei, n = _edge_index([(0, 1), (1, 2)], 3)
    stats = describe_topology_statistics(ei, n)
    assert stats["num_nodes"] == 3
    assert stats["degree"]["min"] == 1 and stats["degree"]["max"] == 2
    lo, hi = stats["feature_range"]["normalized_degree"]
    assert hi <= 1.0 and lo >= 0.0


def test_known_feature_list():
    assert "degree" in KNOWN_TOPOLOGY_FEATURES
    assert "normalized_degree" in KNOWN_TOPOLOGY_FEATURES
