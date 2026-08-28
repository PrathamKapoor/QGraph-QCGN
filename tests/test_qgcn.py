"""BasicQGCN model tests: construction, forward/backward contracts, checkpoints."""

from __future__ import annotations

import pytest
import torch
from torch_geometric.data import Data

from qgraph.models.qgcn import BasicQGCNGraphClassifier, BasicQGCNNodeClassifier


def test_node_qgcn_forward_backward(tiny_node_data, tiny_quantum_cfg):
    d = tiny_node_data
    model = BasicQGCNNodeClassifier(input_dim=int(d.x.shape[1]), hidden_dim=8,
                                    num_classes=3, num_gcn_layers=2, dropout=0.0,
                                    quantum=tiny_quantum_cfg, seed=7)
    logits = model(d, mask=d.train_mask)
    assert logits.shape == (int(d.train_mask.sum()), 3)
    loss = torch.nn.functional.cross_entropy(logits, d.y[d.train_mask])
    loss.backward()
    assert layer_grads_finite(model)
    # quantum + classical + head all participate
    assert model.qlayer.theta.grad is not None


def test_node_qgcn_full_graph_mode(tiny_node_data, tiny_quantum_cfg):
    d = tiny_node_data
    model = BasicQGCNNodeClassifier(input_dim=int(d.x.shape[1]), hidden_dim=8,
                                    num_classes=3, quantum=tiny_quantum_cfg, seed=7)
    with torch.no_grad():
        logits = model(d)     # no mask: runs circuits for every node (inference path)
    assert logits.shape == (d.x.shape[0], 3)


def test_graph_qgcn_forward_backward(tiny_graph_list, tiny_quantum_cfg):
    from torch_geometric.loader import DataLoader

    model = BasicQGCNGraphClassifier(
        input_dim=int(tiny_graph_list[0].x.shape[1]), hidden_dim=6, num_classes=2,
        dropout=0.0, pooling="mean", quantum={**tiny_quantum_cfg,
                                             "quantum_input_dim": min(2, tiny_quantum_cfg["n_qubits"])},
        seed=7)
    batch = next(iter(DataLoader(tiny_graph_list, batch_size=5)))
    logits = model(batch)
    assert logits.shape == (batch.num_graphs, 2)
    loss = torch.nn.functional.cross_entropy(logits, batch.y)
    loss.backward()
    assert layer_grads_finite(model)


def test_invalid_pooling_rejected(tiny_quantum_cfg):
    with pytest.raises(ValueError):
        BasicQGCNGraphClassifier(input_dim=3, hidden_dim=4, num_classes=2,
                                 pooling="attention_magic",
                                 quantum=tiny_quantum_cfg)


def test_qgcn_checkpoint_roundtrip(tiny_node_data, tiny_quantum_cfg):
    from qgraph.training.engine_utils import (
        load_checkpoint_payload,
        restore_model_weights,
        save_checkpoint,
    )
    import tempfile, os

    d = tiny_node_data
    model = BasicQGCNNodeClassifier(input_dim=int(d.x.shape[1]), hidden_dim=8,
                                    num_classes=3, dropout=0.0,
                                    quantum=tiny_quantum_cfg, seed=7)
    with tempfile.TemporaryDirectory() as td:
        ck = os.path.join(td, "ck.pt")
        save_checkpoint(ck, model, config_subset=model.config, epoch=3)
        clone = BasicQGCNNodeClassifier(**model.config)
        payload = load_checkpoint_payload(ck)
        restore_model_weights(clone, payload)
        assert payload["epoch"] == 3
        clone.eval(); model.eval()
        with torch.no_grad():
            a = model(d, mask=d.test_mask)
            b = clone(d, mask=d.test_mask)
        assert torch.allclose(a, b)


def layer_grads_finite(model) -> bool:
    return all(p.grad is None or torch.isfinite(p.grad).all()
               for p in model.parameters())
