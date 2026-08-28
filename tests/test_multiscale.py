"""Stage 4 MultiScaleQGCN tests (Phases H, R: forward, backward, gradient reach,
checkpoint roundtrip, and frozen-backend regression guard).
"""

from __future__ import annotations

import os
import tempfile

import pytest
import torch
from torch_geometric.data import Data

from qgraph.data.synthetic import make_synthetic_graph_list, make_synthetic_node_data
from qgraph.models.multiscale import (
    MultiScaleQGCNGraphClassifier,
    MultiScaleQGCNNodeClassifier,
)
from qgraph.quantum.backends import QBACKEND_V1
from qgraph.training.engine_utils import (
    load_checkpoint_payload,
    rebuild_model_from_checkpoint,
    restore_model_weights,
    save_checkpoint,
)


@pytest.fixture(scope="module")
def tiny_node_data():
    return make_synthetic_node_data(n_nodes=32, feature_dim=4, n_classes=3,
                                    validation_split=0.25, test_split=0.25, seed=7)


def test_frozen_backend_rejects_modifications():
    """Regression guard: no experiment may silently change the frozen QBACKEND_V1."""
    with pytest.raises(ValueError):
        MultiScaleQGCNNodeClassifier(input_dim=4, hidden_dim=8, num_classes=2,
                                     quantum={"encoding": "reuploading"}, seed=0)


def test_frozen_backend_accepts_explicit_redeclaration():
    """Identical re-declaration of the same backend is allowed (configs are explicit)."""
    MultiScaleQGCNNodeClassifier(input_dim=4, hidden_dim=8, num_classes=2,
                                 quantum=dict(QBACKEND_V1), seed=0)


def test_unknown_scale_rejected():
    with pytest.raises(ValueError) as exc:
        MultiScaleQGCNNodeClassifier(input_dim=4, hidden_dim=8, num_classes=2,
                                     scales=("h0", "h4"), seed=0)
    assert "Unknown scale names" in str(exc.value)


def test_h0_must_be_present():
    with pytest.raises(ValueError):
        MultiScaleQGCNNodeClassifier(input_dim=4, hidden_dim=8, num_classes=2,
                                     scales=("h1", "h2"), seed=0)


def test_fusion_validation():
    with pytest.raises(ValueError):
        MultiScaleQGCNNodeClassifier(input_dim=4, hidden_dim=8, num_classes=2,
                                     fusion="lstm", seed=0)
    # mean and concat both build without error
    for f in ("concat", "mean"):
        MultiScaleQGCNNodeClassifier(input_dim=4, hidden_dim=8, num_classes=2,
                                     fusion=f, seed=0)


def test_node_forward_shapes_per_scale_subset(tiny_node_data):
    d = tiny_node_data
    for scales in (("h0",), ("h0", "h1"), ("h0", "h1", "h2"),
                   ("h0", "hg"), ("h0", "h1", "h2", "hg")):
        m = MultiScaleQGCNNodeClassifier(input_dim=d.x.shape[1], hidden_dim=8,
                                         num_classes=3, scales=scales,
                                         seed=0)
        logits = m(d, mask=d.train_mask)
        assert logits.shape == (int(d.train_mask.sum()), 3)


def test_node_output_varies_with_topology(tiny_node_data):
    """Two graphs with different topology should produce different embeddings."""
    d = tiny_node_data
    m = MultiScaleQGCNNodeClassifier(input_dim=d.x.shape[1], hidden_dim=8,
                                     num_classes=3, seed=0)
    m.eval()
    with torch.no_grad():
        a = m(d)
    # shuffle the graph edges to a different but plausible topology
    d2 = d.clone()
    perm = torch.randperm(d.edge_index.size(1), generator=torch.Generator().manual_seed(99))
    d2.edge_index = d.edge_index[:, perm]
    m.eval()
    with torch.no_grad():
        b = m(d2)
def test_node_output_varies_with_topology(tiny_node_data):
    """Random-edge graph (preserving the expected number of edges) should produce
    measurably different embeddings than the original graph; this is a strict but
    valid invariant of the multi-scale model."""
    d = tiny_node_data
    m = MultiScaleQGCNNodeClassifier(input_dim=d.x.shape[1], hidden_dim=8,
                                     num_classes=3, seed=0)
    m.eval()
    with torch.no_grad():
        a = m(d)
    d2 = d.clone()
    n, k = d.x.size(0), d.edge_index.size(1)
    torch.manual_seed(123)
    pairs = torch.randint(0, n, (2, k))
    d2.edge_index = pairs
    with torch.no_grad():
        b = m(d2)
    # global mean of |a| vs |b| per node-vector — different graphs must shift
    # the embedding's central tendency at minimum.
    assert not torch.allclose(a.mean(0), b.mean(0), atol=1e-4)


def test_node_graph_output_dim_matches_zx_contract(tiny_node_data):
    d = tiny_node_data
    m = MultiScaleQGCNNodeClassifier(input_dim=d.x.shape[1], hidden_dim=8,
                                     num_classes=3, seed=0)
    assert m.head.in_features == 4 * 2   # 4 qubits * 2 axes (z, x)


def test_gradients_reach_every_part(tiny_node_data):
    d = tiny_node_data
    m = MultiScaleQGCNNodeClassifier(input_dim=d.x.shape[1], hidden_dim=8,
                                     num_classes=3, seed=0)
    opt = torch.optim.Adam(m.parameters(), lr=0.05)
    before = {n: p.detach().clone() for n, p in m.named_parameters()}
    logits = m(d, mask=d.train_mask)
    loss = torch.nn.functional.cross_entropy(logits, d.y[d.train_mask])
    loss.backward()
    opt.step()
    moved = [n for n, p in m.named_parameters()
             if not torch.equal(before[n], p.detach())]
    groups_hit = {
        "conv":      any(n.startswith("conv") for n in moved),
        "scale_projs": any("scale_projs" in n for n in moved),
        "q_proj":     any(n.startswith("q_projection") for n in moved),
        "quantum":    any(n.startswith("qlayer") for n in moved),
        "head":       any(n.startswith("head") for n in moved),
    }
    missing = [g for g, ok in groups_hit.items() if not ok]
    assert not missing, f"no gradient reach in groups {missing}; moved params: {moved}"


def test_graph_task_pools_correctly(tiny_node_data):
    graphs = make_synthetic_graph_list(n_graphs=4, min_nodes=4, max_nodes=6,
                                        feature_dim=4, n_classes=2, seed=0)
    from torch_geometric.loader import DataLoader
    loader = DataLoader(graphs, batch_size=4, shuffle=False)
    batch = next(iter(loader))
    m = MultiScaleQGCNGraphClassifier(input_dim=4, hidden_dim=8, num_classes=2, seed=0)
    out = m(batch)
    assert out.shape == (batch.num_graphs, 2)


def test_checkpoint_roundtrip(tiny_node_data):
    d = tiny_node_data
    m = MultiScaleQGCNNodeClassifier(input_dim=d.x.shape[1], hidden_dim=8,
                                     num_classes=3, seed=0)
    with tempfile.TemporaryDirectory() as td:
        ck = os.path.join(td, "ck.pt")
        save_checkpoint(ck, m, config_subset=m.config, epoch=4)
        payload = load_checkpoint_payload(ck)
        clone = rebuild_model_from_checkpoint(payload)
        clone.load_state_dict(payload["model_state"])
        m.eval(); clone.eval()
        with torch.no_grad():
            a = m(d, mask=d.test_mask)
            b = clone(d, mask=d.test_mask)
        assert torch.allclose(a, b, atol=1e-6)


def test_per_node_trace_contract(tiny_node_data):
    d = tiny_node_data
    m = MultiScaleQGCNNodeClassifier(input_dim=d.x.shape[1], hidden_dim=8,
                                     num_classes=3, seed=0)
    m.eval()
    trace = m.per_node_trace(d)
    for k in ("node_ids", "scales", "hg_per_node", "projected", "fused",
              "quantum_input", "quantum_output", "logits", "labels"):
        assert k in trace, f"trace key missing: {k}"
    # all scales present in the artifact
    for s in ("h0", "h1", "h2"):
        assert s in trace["scales"]
    # quantum output width = 4 wires * 2 axes (zx)
    assert len(trace["quantum_output"][0]) == 8


def test_resource_report_counts_separate_budgets(tiny_node_data):
    d = tiny_node_data
    m = MultiScaleQGCNNodeClassifier(input_dim=d.x.shape[1], hidden_dim=8,
                                     num_classes=3, seed=0)
    rep = m.resource_report()
    assert rep["n_scale_projection_params"] > 0
    assert rep["n_quantum_projection_params"] > 0
    assert rep["n_classifier_params"] > 0
    assert rep["n_quantum_trainable"] > 0
    assert (rep["n_scale_projection_params"] + rep["n_quantum_projection_params"]
            + rep["n_classifier_params"] + rep["n_quantum_trainable"]
            <= rep["n_trainable_params_total"])
