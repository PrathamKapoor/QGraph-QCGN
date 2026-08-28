"""Classical GCN model tests."""

from __future__ import annotations

import pytest
import torch

from qgraph.models.classical import GCNGraphClassifier, GCNNodeClassifier


def _tiny_graph(tiny_node_data):
    return tiny_node_data


def test_node_classifier_forward_shapes(tiny_node_data):
    d = tiny_node_data
    model = GCNNodeClassifier(input_dim=d.x.shape[1], hidden_dim=8,
                              num_classes=3, num_layers=2, dropout=0.0)
    logits_full = model(d)
    assert logits_full.shape == (d.x.shape[0], 3)
    logits_masked = model(d, mask=d.train_mask)
    assert logits_masked.shape == (int(d.train_mask.sum()), 3)


def test_node_classifier_gradients_flow(tiny_node_data):
    d = tiny_node_data
    model = GCNNodeClassifier(input_dim=d.x.shape[1], hidden_dim=8,
                              num_classes=3, num_layers=2, dropout=0.0)
    logits = model(d, mask=d.train_mask)
    loss = torch.nn.functional.cross_entropy(logits, d.y[d.train_mask])
    loss.backward()
    grads_ok = [p.grad is not None and torch.isfinite(p.grad).all()
                for p in model.parameters() if p.requires_grad]
    assert all(grads_ok)
    # every parameter participates (no dead branch in the plain stack)
    assert all(p.grad is not None for p in model.parameters())


def test_model_config_roundtrip(tiny_node_data):
    d = tiny_node_data
    model = GCNNodeClassifier(input_dim=d.x.shape[1], hidden_dim=8,
                              num_classes=3, num_layers=3)
    clone = GCNNodeClassifier(**model.config)
    clone.load_state_dict(model.state_dict())
    model.eval()
    clone.eval()
    with torch.no_grad():
        out_a = model(d)
        out_b = clone(d)
    assert torch.allclose(out_a, out_b)


def test_unknown_activation_rejected():
    with pytest.raises(Exception) as exc:
        GCNNodeClassifier(input_dim=3, hidden_dim=4, num_classes=2,
                          activation="swish112")
    assert "Unknown activation" in str(exc.value)


def test_graph_classifier_pools_and_trains(tiny_graph_list):
    from torch_geometric.loader import DataLoader

    model = GCNGraphClassifier(input_dim=tiny_graph_list[0].x.shape[1],
                               hidden_dim=8, num_classes=2, pooling="mean")
    loader = DataLoader(tiny_graph_list, batch_size=4)
    batch = next(iter(loader))
    logits = model(batch)
    assert logits.shape == (batch.num_graphs, 2)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    before = [p.detach().clone() for p in model.parameters()]
    loss = torch.nn.functional.cross_entropy(logits, batch.y)
    loss.backward()
    opt.step()
    moved = any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))
    assert moved
