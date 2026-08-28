"""Quantum-stack tests: device contract, encodings, ansatz, circuit schedule,
measurement identity checks, layer gradients (parameter-shift exactness),
and unknown-component errors.

Gradient tests use float64 + tiny circuits so finite-difference comparisons are tight.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from qgraph.errors import ConfigError, UnknownComponentError
from qgraph.quantum import QuantumLayer
from qgraph.quantum import encodings as enc_mod
from qgraph.quantum.ansatz import init_theta, n_theta_params
from qgraph.quantum.circuit import build_circuit, encoder_gate_placements
from qgraph.quantum.device import resolve_backend
from qgraph.quantum.measurement import z_expectation_generic, z_expectation_vector
from qgraph.quantum.ops import evaluate_batch
from qgraph.utils.seeding import set_seed


# ---------------------------------------------------------------------------
# device / validation
# ---------------------------------------------------------------------------


def test_backend_validation():
    spec = resolve_backend("statevector", n_qubits=3)
    assert spec.mode == "analytic" and spec.shots is None
    with pytest.raises(ConfigError):
        resolve_backend("statevector", n_qubits=3, shots=100)
    with pytest.raises(ConfigError):
        resolve_backend("quantum_computer", n_qubits=3)
    with pytest.raises(ConfigError):
        resolve_backend("statevector", n_qubits=0)


def test_layer_configuration_errors():
    with pytest.raises(ConfigError):
        QuantumLayer(input_dim=2, n_qubits=0)
    with pytest.raises(ConfigError):
        QuantumLayer(input_dim=2, n_qubits=2, depth=0)
    with pytest.raises(ConfigError):
        QuantumLayer(input_dim=2, n_qubits=2, encoding="fourier_fake")
    with pytest.raises(ConfigError):
        QuantumLayer(input_dim=2, n_qubits=2, measurement="pauli_x")


def test_encoder_input_dim_contract():
    enc = enc_mod.build_encoder("angle", n_qubits=3)
    with pytest.raises(ValueError):
        enc.validate_input_dim(5)  # angle needs input_dim == n_qubits
    ru = enc_mod.build_encoder("reuploading", n_qubits=3)
    with pytest.raises(ValueError):
        ru.validate_input_dim(99)


# ---------------------------------------------------------------------------
# circuit structure
# ---------------------------------------------------------------------------


def test_angle_encoding_schedule_sizes():
    encoder = enc_mod.build_encoder("angle", n_qubits=3)
    template, sched = build_circuit(encoder=encoder, depth=2, ansatz="ryrz",
                                    entanglement="ring")
    placements = encoder_gate_placements(encoder, 2)
    assert len(placements) == 3                     # one data gate per wire
    assert sched.n_inputs == 3
    assert sched.n_theta == n_theta_params("ryrz", 3, 2)   # 2 rot * 3 wires * 2 depth
    assert template.num_qubits == 3
    assert len(sched.input_params) == len(set(id(p) for p in sched.input_params))


def test_reuploading_enters_data_multiple_layers():
    encoder = enc_mod.build_encoder("reuploading", n_qubits=2)
    _, sched1 = build_circuit(encoder=encoder, depth=1, ansatz="ry", entanglement="linear")
    _, sched2 = build_circuit(encoder=encoder, depth=2, ansatz="ry", entanglement="linear")
    n_data_gates_1 = sum(1 for k, _ in sched1.sources if k == "input")
    n_data_gates_2 = sum(1 for k, _ in sched2.sources if k == "input")
    assert n_data_gates_2 > n_data_gates_1          # data re-enters deeper layers
    assert sched2.n_inputs <= 2                     # consumes only the projected dim
    # angle encoding must NOT scale its data gates with depth
    ang = enc_mod.build_encoder("angle", n_qubits=2)
    _, sched_ang = build_circuit(encoder=ang, depth=2, ansatz="ry", entanglement="linear")
    assert sum(1 for k, _ in sched_ang.sources if k == "input") == 2


def test_theta_init_reproducible():
    t1 = init_theta("ryrz", 2, 1, std=0.1, seed=123)
    t2 = init_theta("ryrz", 2, 1, std=0.1, seed=123)
    assert torch.allclose(t1, t2)
    t3 = init_theta("ryrz", 2, 1, std=0.1, seed=124)
    assert not torch.allclose(t1, t3)
    assert abs(float(t1.std())) < 0.5  # small-magnitude init


# ---------------------------------------------------------------------------
# measurement correctness
# ---------------------------------------------------------------------------


def test_measurement_fast_path_matches_reference():
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector

    qc = QuantumCircuit(3)
    qc.ry(0.7, 0)
    qc.ry(-1.1, 1)
    qc.cx(0, 1)
    qc.rz(0.3, 2)
    sv = Statevector.from_instruction(qc)
    fast = z_expectation_vector(sv)
    ref = np.array([z_expectation_generic(sv, w) for w in range(3)])
    assert np.abs(fast - ref).max() < 1e-12
    # |0...0> has all Z expectations exactly +1
    zero_sv = Statevector.from_instruction(QuantumCircuit(3))
    assert np.allclose(z_expectation_vector(zero_sv), 1.0)


# ---------------------------------------------------------------------------
# layer behavior + parameter-shift exactness (mandatory-style gate)
# ---------------------------------------------------------------------------


def _fd_grads(layer, x, eps=1e-5):
    """Central finite differences for theta and x around the current point."""
    def loss_fn(x_v, th_v):
        from qgraph.quantum.bridge import param_shift_quantum  # noqa: F401
        proj = layer.projection(x_v)
        ang = math.pi * torch.tanh(proj)
        out, _ = evaluate_batch(layer.template, layer._template_save,
                                layer.schedule.input_params, layer.schedule.theta_params,
                                X=ang.detach().numpy(), theta=th_v.detach().numpy(),
                                param_slots=layer.schedule.param_slots)
        return float((out ** 2).sum())

    g_th = torch.zeros_like(layer.theta)
    for k in range(layer.theta.numel()):
        tp = layer.theta.detach().clone(); tp[k] += eps
        tm = layer.theta.detach().clone(); tm[k] -= eps
        g_th[k] = (loss_fn(x, tp) - loss_fn(x, tm)) / (2 * eps)
    g_x = torch.zeros_like(x)
    for b in range(x.shape[0]):
        for j in range(x.shape[1]):
            xp = x.clone(); xp[b, j] += eps
            xm = x.clone(); xm[b, j] -= eps
            g_x[b, j] = (loss_fn(xp, layer.theta) - loss_fn(xm, layer.theta)) / (2 * eps)
    return g_th, g_x


@pytest.mark.parametrize("encoding", ["angle", "reuploading"])
@pytest.mark.parametrize("backend", ["statevector", "aer_statevector"])
def test_quantum_layer_parameter_shift_exact(encoding, backend):
    torch.set_default_dtype(torch.float64)
    try:
        set_seed(0)
        torch.manual_seed(0)
        layer = QuantumLayer(input_dim=2, n_qubits=2, quantum_input_dim=2, depth=2,
                             encoding=encoding, ansatz="ryrz", entanglement="linear",
                             seed=7, backend=backend)
        x = torch.tensor([[0.3, -0.7], [1.1, 0.4]], requires_grad=True)
        out = layer(x)
        assert out.shape == (2, 2)
        assert out.abs().max() <= 1.0 + 1e-9            # valid expectations
        out.pow(2).sum().backward()

        fd_th, fd_x = _fd_grads(layer, x.detach())
        assert (layer.theta.grad - fd_th).abs().max() < 1e-6
        assert (x.grad - fd_x).abs().max() < 1e-6
    finally:
        torch.set_default_dtype(torch.float32)


def test_projection_path_gets_gradients(tiny_quantum_cfg):
    """input_dim(5) -> quantum_input_dim(2): trainable projection must receive grads."""
    set_seed(0)
    torch.manual_seed(0)
    layer = QuantumLayer(input_dim=5, **{**tiny_quantum_cfg}, seed=7)
    assert isinstance(layer.projection, torch.nn.Linear)
    x = torch.randn(3, 5)
    layer(x).pow(2).sum().backward()
    assert layer.projection.weight.grad is not None
    assert torch.isfinite(layer.projection.weight.grad).all()


def test_layer_trainable_step_changes_params(tiny_quantum_cfg):
    set_seed(0)
    torch.manual_seed(0)
    layer = QuantumLayer(input_dim=2, **tiny_quantum_cfg, seed=7)
    x = torch.randn(4, 2)
    opt = torch.optim.Adam(layer.parameters(), lr=0.05)
    th_before = layer.theta.detach().clone()
    out = layer(x)
    out.pow(2).sum().backward()
    opt.step()
    assert not torch.allclose(th_before, layer.theta.detach())
    assert torch.isfinite(out).all()


def test_resource_report_contents(tiny_quantum_cfg):
    layer = QuantumLayer(input_dim=2, **tiny_quantum_cfg, seed=7)
    rep = layer.resource_report()
    for key in ("n_qubits", "depth", "encoding", "measurement",
                "n_trainable_quantum_params", "total_trainable_params_in_layer",
                "circuit_evals_backward_per_sample"):
        assert key in rep
    assert rep["shots"] is None and "analytic" in rep["execution_mode"]
