"""Stage 3 infrastructure tests: measurement axes, projection widening, diagnostics."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from qiskit.quantum_info import SparsePauliOp, Statevector

from qgraph.evaluation.diagnostics import (
    collapse_diagnostics,
    gradient_diagnostics,
    parameter_sensitivity,
)
from qgraph.quantum.layer import QuantumLayer


def _ref_expectation(circ, axis: str, wire: int) -> float:
    label = ["I"] * circ.num_qubits
    label[circ.num_qubits - 1 - wire] = axis.upper()
    sv = Statevector.from_instruction(circ)
    return float(sv.expectation_value(SparsePauliOp("".join(label))).real)


def test_measurement_zx_matches_pauli_references():
    torch.set_default_dtype(torch.float64)
    try:
        torch.manual_seed(1)
        layer = QuantumLayer(input_dim=2, n_qubits=2, quantum_input_dim=2, depth=2,
                             encoding="angle", ansatz="ryrz", entanglement="ring",
                             measurement="zx", backend="statevector", seed=5).double()
        x = torch.randn(2, 2, dtype=torch.float64)
        out = layer(x)
        assert out.shape == (2, 4)          # [z(2), x(2)] per output contract
        with torch.no_grad():
            ang = math.pi * torch.tanh(layer.projection(x[:1]))
            binding = {p: float(ang[0, j]) for j, p in enumerate(layer.schedule.input_params)}
            binding.update({p: float(layer.theta.detach()[k])
                            for k, p in enumerate(layer.schedule.theta_params)})
            circ = layer.template.assign_parameters(binding)
            cx = circ.copy()
            for w in range(2):
                cx.h(w)
            ref = np.array([[_ref_expectation(circ, "z", w) for w in range(2)],
                            [_ref_expectation(cx, "z", w) for w in range(2)]]).flatten()
        err = np.abs(ref - out[0].detach().numpy()).max()
        assert err < 1e-9
        loss = out.pow(2).sum(); loss.backward()
        assert layer.theta.grad is not None and layer.theta.grad.abs().sum() > 0
    finally:
        torch.set_default_dtype(torch.float32)


def test_unknown_measurement_rejected():
    with pytest.raises(Exception) as excinfo:
        QuantumLayer(input_dim=2, n_qubits=2, measurement="pauliweb")
    assert "Unknown measurement" in str(excinfo.value)


def test_reuploading_projection_widening_contract():
    """Stage 3 Phase M enabler: re-uploading may project to > n_qubits (up to 4N)."""
    layer = QuantumLayer(input_dim=8, n_qubits=3, quantum_input_dim=6, depth=2,
                         encoding="reuploading", ansatz="ryrz", entanglement="ring",
                         seed=7)
    assert isinstance(layer.projection, torch.nn.Linear)
    assert layer.projection.weight.shape == (6, 8)
    z = layer(torch.randn(3, 8))
    assert z.shape == (3, 3) and float(z.abs().max()) <= 1 + 1e-9
    # angle encoding still refuses wide projections with a clear message
    from qgraph.errors import ConfigError

    with pytest.raises(ConfigError):
        QuantumLayer(input_dim=8, n_qubits=3, quantum_input_dim=6,
                     encoding="angle", seed=7)


def test_collapse_diagnostics_detects_constant_vs_rich():
    const = np.ones((20, 4)) * 0.5
    d0 = collapse_diagnostics(const, np.zeros(20, dtype=int))
    assert d0["n_dimensions_with_var_below_1e_6"] == 4
    assert d0["effective_rank_participation_ratio"] < 0.01

    rng = np.random.default_rng(0)
    rich = rng.normal(size=(60, 4))
    labels = np.array([0] * 30 + [1] * 30)
    rich[30:] += np.array([3.0, 0.0, 0.0, 0.0])       # separable shift
    d1 = collapse_diagnostics(rich, labels)
    assert d1["effective_rank_participation_ratio"] > 1.5
    assert d1["separation_ratio_between_over_within"] > 1.0


def test_gradient_diagnostics_groups_and_metrics():
    set_seed = None
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.ReLU(),
                                torch.nn.Linear(4, 2))
    x = torch.randn(6, 4); y = torch.randint(0, 2, (6,))
    rep = {}
    def step():
        rep["loss"] = torch.nn.functional.cross_entropy(model(x), y)
        rep["loss"].backward()

    gd = gradient_diagnostics(model, step)
    flat = {k: v for k, v in gd["groups"].items()}
    keys = list(flat)
    assert len(keys) >= 1
    some = flat[keys[0]]
    assert {"n_params", "mean_abs_grad", "median_abs_grad", "max_abs_grad",
            "std_abs_grad", "frac_near_zero_below_1e-9"} <= set(some)
    assert "low-gradient" in gd["terminology_note"]
