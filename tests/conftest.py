"""Shared tiny fixtures for fast, offline unit tests (synthetic data only)."""

from __future__ import annotations

import pytest

from qgraph.data.synthetic import make_synthetic_graph_list, make_synthetic_node_data


@pytest.fixture(scope="session")
def tiny_node_data():
    return make_synthetic_node_data(n_nodes=40, feature_dim=5, n_classes=3,
                                    validation_split=0.2, test_split=0.2, seed=3)


@pytest.fixture(scope="session")
def tiny_graph_list():
    return make_synthetic_graph_list(n_graphs=10, min_nodes=5, max_nodes=8,
                                     feature_dim=4, n_classes=2, seed=3)


@pytest.fixture()
def tiny_quantum_cfg():
    """Smallest sane quantum config for tests: 2 qubits, depth 1."""
    return {
        "n_qubits": 2,
        "quantum_input_dim": 2,
        "depth": 1,
        "encoding": "angle",
        "ansatz": "ryrz",
        "entanglement": "linear",
    }
