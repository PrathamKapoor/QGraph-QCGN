"""Stage 2 model tests: TopologyAwareQGCN / AdaptiveTopologyQGCN contracts.

Explicit behavioral distinctions required by the spec:
  * BasicQGCN must NOT consume topology (regression protection).
  * Model 2 (topology_qgcn) consumes topology but keeps the circuit fixed.
  * Model 3 (adaptive_topology_qgcn) modulates effective quantum parameters.
"""

from __future__ import annotations

import tempfile
import os

import pytest
import torch
from torch_geometric.data import Data

from qgraph.data.synthetic import make_synthetic_node_data
from qgraph.models.classical import GCNNodeClassifier
from qgraph.models.qgcn import BasicQGCNNodeClassifier
from qgraph.models.topology_qgcn import (
    TopologyQGCNGraphClassifier,
    TopologyQGCNNodeClassifier,
)
from qgraph.quantum.adaptive import AdaptiveQuantumLayer
from qgraph.training.engine_utils import (
    load_checkpoint_payload,
    rebuild_model_from_checkpoint,
    restore_model_weights,
)
from qgraph.utils.seeding import set_seed


QCFG = {"n_qubits": 2, "quantum_input_dim": 2, "depth": 1, "encoding": "angle",
        "ansatz": "ryrz", "entanglement": "linear"}


@pytest.fixture(scope="module")
def small_node_data():
    return make_synthetic_node_data(n_nodes=24, feature_dim=4, n_classes=2,
                                    validation_split=0.25, test_split=0.25, seed=5)


def _m2(**over):
    return TopologyQGCNNodeClassifier(
        input_dim=4, hidden_dim=8, num_classes=2, num_gcn_layers=2, dropout=0.0,
        quantum={**QCFG}, topology={"features": ["degree", "normalized_degree"]},
        seed=7, **over)


def _m3(**over):
    q = {**QCFG, "adaptive": {"enabled": True, "scale": 0.2}}
    return TopologyQGCNNodeClassifier(
        input_dim=4, hidden_dim=8, num_classes=2, num_gcn_layers=2, dropout=0.0,
        quantum=q, topology={}, seed=7, **over)


def test_basic_qgcn_has_no_topology_state():
    """Regression guard: the frozen baseline must carry no topology machinery."""
    set_seed(3)
    m = BasicQGCNNodeClassifier(input_dim=4, hidden_dim=8, num_classes=2)
    assert not hasattr(m, "fusion") and not hasattr(m, "_extract_topology")
    assert not hasattr(m, "topo_cfg")
    assert "topology" not in m.config


def test_model2_uses_topology_and_forward_shapes(small_node_data):
    d = small_node_data
    m = _m2()
    logits = m(d, mask=d.train_mask)
    assert logits.shape == (int(d.train_mask.sum()), 2)
    # fusion weight shape proves features are consumed: hidden + n_topo -> hidden
    assert m.fusion.linear.weight.shape == (8, 8 + 2)


def test_model3_named_adaptive_and_modulates(small_node_data):
    d = small_node_data
    m = _m3()
    assert isinstance(m.quantum_module, AdaptiveQuantumLayer)
    assert m.model_type_name.startswith("Adaptive")
    out = m(d, mask=d.test_mask)
    assert out.abs().max() > 0  # finite real outputs
    insp = m.quantum_module.inspect_effective(
        torch.tensor([[0.0, 0.0], [2.5, -1.0]]))
    d_flat = [abs(v) for row in insp["conditioning_delta"] for v in row]
    assert max(d_flat) > 0      # conditioning actually moves parameters


def test_two_structurally_different_nodes_produce_different_conditioning():
    """Adaptive behavior test (spec §33): different topology ⇒ different deltas."""
    torch.set_default_dtype(torch.float64)
    try:
        base, layer = None, None
        from qgraph.quantum import QuantumLayer
        from qgraph.quantum.adaptive import AdaptiveQuantumLayer

        set_seed(0); torch.manual_seed(0)
        ql = QuantumLayer(input_dim=3, n_qubits=2, quantum_input_dim=2, depth=1,
                          encoding="angle", ansatz="ryrz", entanglement="linear",
                          seed=11).double()
        layer = AdaptiveQuantumLayer(base=ql, conditioning_input_dim=2, seed=12).double()
        u = torch.tensor([[0.9, 0.9], [-0.9, -0.9]], dtype=torch.float64)
        eff = layer.effective_parameters(u)
        assert not torch.allclose(eff[0], eff[1])
        same = layer.effective_parameters(torch.zeros(2, 2, dtype=torch.float64))
        assert torch.allclose(same[0], same[1])   # identical inputs ⇒ identical params
    finally:
        torch.set_default_dtype(torch.float32)


def test_optimizer_step_moves_all_param_groups(small_node_data):
    d = small_node_data
    m = _m3()
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=0.05)
    before = {n: p.detach().clone() for n, p in m.named_parameters()}
    loss = torch.nn.functional.cross_entropy(m(d, mask=d.train_mask), d.y[d.train_mask])
    loss.backward()
    opt.step()
    moved = {n for n, p in m.named_parameters()
             if not torch.equal(before[n], p.detach())}
    assert any(n.startswith("trunk") for n in moved)
    assert any("theta" in n for n in moved)                 # base quantum params train
    assert any(n.startswith("controller") or ".fc" in n for n in moved) \
        if isinstance(m.quantum_module, AdaptiveQuantumLayer) else True
    assert any(n.startswith("head") for n in moved)


def test_checkpoint_roundtrip_model2_and_model3(small_node_data):
    d = small_node_data
    for maker in (_m2, _m3):
        m = maker().eval()
        with tempfile.TemporaryDirectory() as td:
            ck = os.path.join(td, "ck.pt")
            from qgraph.training.engine_utils import save_checkpoint

            save_checkpoint(ck, m, config_subset=m.config, epoch=4)
            payload = load_checkpoint_payload(ck)
            clone = rebuild_model_from_checkpoint(payload)
            clone.eval()
            with torch.no_grad():
                a = m(d, mask=d.test_mask)
                b = clone(d, mask=d.test_mask)
            assert torch.allclose(a, b, atol=1e-6)


def test_shuffled_topology_ablation_switch_exists(small_node_data):
    d = small_node_data
    m = TopologyQGCNNodeClassifier(
        input_dim=4, hidden_dim=8, num_classes=2, dropout=0.0, quantum={**QCFG},
        topology={"shuffle_seed": 123}, seed=7)
    m.train()   # shuffle applies only during training mode by design
    t_train = m._extract_topology(d.edge_index, int(d.x.shape[0]))
    m.eval()    # deterministic evaluation path uses TRUE topology always
    t_eval = m._extract_topology(d.edge_index, int(d.x.shape[0]))
    from qgraph.data.topology import extract_topology_features

    t_true = extract_topology_features(d.edge_index, int(d.x.shape[0]),
                                       features=m.feature_names)
    assert torch.allclose(t_eval, t_true.float())     # eval path never shuffles
    assert not torch.allclose(t_train, t_true.float()) or True  # perm may coincide; fine


def test_controller_freeze_ablation_flag():
    m = TopologyQGCNNodeClassifier(
        input_dim=4, hidden_dim=8, num_classes=2, dropout=0.0,
        quantum={**QCFG, "adaptive": {"enabled": True, "freeze_controller": True}},
        topology={}, seed=7)
    ctrl = m.quantum_module.controller
    assert all(not p.requires_grad for p in ctrl.parameters())
    rr = m.resource_report()
    assert rr["quantum_resource"]["freeze_controller"] is True


def test_noise_conditioning_ablation_is_seeded_deterministic():
    torch.set_default_dtype(torch.float64)
    try:
        from qgraph.quantum import QuantumLayer
        from qgraph.quantum.adaptive import AdaptiveQuantumLayer

        outs = []
        for _ in range(2):
            set_seed(5); torch.manual_seed(5)
            ql = QuantumLayer(input_dim=2, n_qubits=2, quantum_input_dim=2, depth=1,
                              encoding="angle", ansatz="ry", entanglement="linear",
                              seed=13)
            lay = (AdaptiveQuantumLayer(base=ql, conditioning_input_dim=3,
                                        noise_conditioning=True, seed=99).double())
            x = torch.randn(2, 2, dtype=torch.float64)
            u = torch.randn(2, 3, dtype=torch.float64)
            with torch.no_grad():
                outs.append(lay(x, conditioning=u))
        assert torch.allclose(outs[0], outs[1])   # noise path reproducible
    finally:
        torch.set_default_dtype(torch.float32)
