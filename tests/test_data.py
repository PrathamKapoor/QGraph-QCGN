"""Data layer tests: loading, structure, statistics, and malformed-input handling."""

from __future__ import annotations

import torch
from torch_geometric.data import Data

from qgraph.data.loaders import load_dataset
from qgraph.data.stats import describe_node_data
from qgraph.data.synthetic import make_synthetic_node_data
from qgraph.data.validation import validate_graph_dataset, validate_node_data
from qgraph.errors import DataValidationError, UnknownComponentError


def test_synthetic_loading_and_structure(tiny_node_data):
    d = tiny_node_data
    assert d.x.shape == (40, 5)
    assert d.y.shape[0] == 40
    assert d.edge_index.shape[0] == 2
    for m in ("train_mask", "val_mask", "test_mask"):
        assert getattr(d, m).dtype == torch.bool
    validate_node_data(d)  # must not raise


def test_split_disjointness_and_coverage(tiny_node_data):
    d = tiny_node_data
    total = int(d.train_mask.sum()) + int(d.val_mask.sum()) + int(d.test_mask.sum())
    assert total == 40  # disjoint by construction
    assert int(d.train_mask.sum()) >= 1


def test_stats_reflect_actual_data(tiny_node_data):
    stats = describe_node_data(tiny_node_data)
    assert stats["n_nodes"] == 40
    assert stats["feature_dim"] == 5
    assert sum(stats["split_sizes"].values()) == 40
    assert sum(stats["label_distribution"].values()) == 40


def test_unknown_dataset_raises():
    try:
        load_dataset({"name": "nope", "task": None})
    except UnknownComponentError as exc:
        assert "Available" in str(exc)
    else:
        raise AssertionError("expected UnknownComponentError")


def test_validation_missing_labels(tiny_node_data):
    broken = Data(x=tiny_node_data.x, edge_index=tiny_node_data.edge_index)
    try:
        validate_node_data(broken)
    except DataValidationError as exc:
        assert "y" in str(exc)
    else:
        raise AssertionError("expected DataValidationError")


def test_validation_mask_overlap(tiny_node_data):
    d = make_synthetic_node_data(n_nodes=20, seed=1)
    d.val_mask = d.train_mask.clone()  # force overlap
    try:
        validate_node_data(d)
    except DataValidationError as exc:
        assert "overlap" in str(exc)
    else:
        raise AssertionError("expected overlap failure")


def test_validation_bad_edge_index():
    g = make_synthetic_node_data(n_nodes=12, seed=5)
    g.edge_index = g.edge_index.clone()
    g.edge_index[0, 0] = 999  # out of range
    try:
        validate_node_data(g)
    except DataValidationError as exc:
        assert "range" in str(exc)
    else:
        raise AssertionError("expected range failure")


def test_validation_nan_features():
    g = make_synthetic_node_data(n_nodes=12, seed=6)
    g.x = g.x.clone()
    g.x[0, 0] = float("nan")
    try:
        validate_node_data(g)
    except DataValidationError as exc:
        assert "NaN" in str(exc)
    else:
        raise AssertionError("expected NaN failure")
    validate_node_data(g, allow_nan=True)  # explicit opt-out works


def test_validation_label_dimension_mismatch():
    from qgraph.data.synthetic import _erdos_renyi_edges

    gen = torch.Generator().manual_seed(0)
    x = torch.randn((10, 3), generator=gen)
    y = torch.randint(0, 2, (9,), generator=gen)  # one short
    ei = _erdos_renyi_edges(10, 0.2, gen)
    masks = (torch.rand(10) < 0.5)
    data = Data(x=x, edge_index=ei, y=y, train_mask=masks,
                val_mask=~masks, test_mask=torch.zeros(10, dtype=torch.bool))
    try:
        validate_node_data(data)
    except DataValidationError as exc:
        assert "disagree" in str(exc)
    else:
        raise AssertionError("expected dimension mismatch failure")


def test_graph_validation_label_bounds(tiny_graph_list):
    validate_graph_dataset(tiny_graph_list, n_classes=2)
    bad = [g.clone() for g in tiny_graph_list]
    bad[0].y = torch.tensor([5])
    try:
        validate_graph_dataset(bad, n_classes=2)
    except DataValidationError:
        pass
    else:
        raise AssertionError("expected label-bounds failure")


def test_real_cora_if_cached():
    """Full check runs when Cora is cached; skipped otherwise (offline-safe)."""
    from pathlib import Path

    if not Path("data/raw/Cora").exists():
        import pytest

        pytest.skip("Cora not downloaded; run scripts/prepare_data.py first")
    bundle = load_dataset({"name": "cora", "task": "node_classification", "root": "data/raw"})
    validate_node_data(bundle.data, n_classes=bundle.num_classes)
    assert bundle.data.x.shape[1] == 1433
