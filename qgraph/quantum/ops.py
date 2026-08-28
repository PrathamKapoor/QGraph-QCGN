"""Numerical execution of bound circuits: exact probabilities -> Pauli-Z features.

Two interchangeable EXECUTION BACKENDS produce identical analytic results
(verified equal to ~1e-16 by tests):

  'statevector'      qiskit.quantum_info.Statevector per circuit (reference path;
                     works everywhere, pure Qiskit).
  'aer_statevector'  qiskit-aer's C++ statevector simulator executing a WHOLE BATCH
                     of bound circuits in one job with save_probabilities output.
                     Same analytic math, ~3x lower per-circuit wall cost; requires
                     the optional dependency qiskit-aer.

Both return <Z_w> per wire computed as sum_x (-1)^{bit_w(x)} P(x); no shots/sampling
anywhere, so results are deterministic and differentiable via parameter shift.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

_AER_SIM = None


def _z_sign_matrix(n_qubits: int) -> np.ndarray:
    """Matrix S with S[w, x] = (-1)^{bit_w(x)} so <Z_w> = S @ probs."""
    basis = np.arange(2**n_qubits)
    signs = 1.0 - 2.0 * ((basis[None, :] >> np.arange(n_qubits)[:, None]) & 1)
    return signs.astype(float)


def _aer_simulator():
    global _AER_SIM
    if _AER_SIM is None:
        try:
            from qiskit_aer import AerSimulator
        except ImportError as exc:  # explicit failure, never a silent fallback
            raise RuntimeError(
                "Execution backend 'aer_statevector' requires the optional package "
                "'qiskit-aer'. Install it with:  pip install qiskit-aer"
            ) from exc
        _AER_SIM = AerSimulator(method="statevector")
    return _AER_SIM


@dataclass
class EvalStats:
    n_circuit_evaluations: int
    elapsed_s: float


def z_from_probs(probs: np.ndarray, n_qubits: int) -> np.ndarray:
    """Pauli-Z expectation per wire from an exact probability vector."""
    return _z_sign_matrix(n_qubits) @ probs


# ---------------------------------------------------------------------------
# Binding helpers shared by both backends
# ---------------------------------------------------------------------------


def _make_binding(input_params, theta_params, param_slots, x_row, theta,
                  theta_row=None):
    binding = {p: float(x_row[s]) for s, p in zip(param_slots, input_params)}
    if theta_row is not None:
        # Stage 2: row-wise effective parameters (B,T) — occurrence k binds theta_row[k]
        binding.update({p: float(theta_row[k]) for k, p in enumerate(theta_params)})
    else:
        binding.update({p: float(theta[k]) for k, p in enumerate(theta_params)})
    return binding


def _shift_binding(binding, param, delta: float):
    shifted = dict(binding)
    shifted[param] = shifted[param] + float(delta)
    return shifted


# ---------------------------------------------------------------------------
# Public evaluation entry points (backend-dispatched)
# ---------------------------------------------------------------------------


def evaluate_batch(
    template_plain: QuantumCircuit,
    template_save: QuantumCircuit | None,
    input_params: list,
    theta_params: list,
    *,
    X: np.ndarray,
    theta: np.ndarray,
    param_slots: list[int] | None = None,
    backend: str = "statevector",
) -> tuple[np.ndarray, EvalStats]:
    """Evaluate <Z> for every row of X: returns (B, N).

    ``template_save`` is required only for the aer backend (carries save_probabilities).
    """
    if param_slots is None:
        param_slots = list(range(len(input_params)))
    n = template_plain.num_qubits
    t0 = time.perf_counter()

    # theta may be (T,) shared across rows, or (B, T) row-wise effective parameters
    # (Stage 2 adaptive conditioning). Row-wise binding changes nothing downstream.
    theta_arr = np.asarray(theta)
    rowwise = theta_arr.ndim == 2
    bindings = [
        _make_binding(input_params, theta_params, param_slots, X[b], theta,
                      theta_row=(theta_arr[b] if rowwise else None))
        for b in range(X.shape[0])
    ]

    if backend == "statevector":
        out = np.empty((len(bindings), n))
        for i, binding in enumerate(bindings):
            sv = Statevector.from_instruction(template_plain.assign_parameters(binding))
            probs = np.abs(sv.data) ** 2
            out[i] = z_from_probs(probs, n)
    elif backend == "aer_statevector":
        if template_save is None:
            raise ValueError("aer backend requires a save_probabilities template copy")
        circuits = [template_save.assign_parameters(b) for b in bindings]
        result = _aer_simulator().run(circuits, shots=None).result()
        out = np.empty((len(circuits), n))
        for i in range(len(circuits)):
            probs = np.asarray(result.data(i)["probabilities"], dtype=float)
            out[i] = z_from_probs(probs, n)
    else:
        raise ValueError(f"Unknown execution backend '{backend}'")

    return out, EvalStats(n_circuit_evaluations=len(bindings),
                          elapsed_s=time.perf_counter() - t0)


def evaluate_single(
    template_plain: QuantumCircuit,
    template_save: QuantumCircuit | None,
    input_params: list,
    theta_params: list,
    *,
    x: np.ndarray,
    theta: np.ndarray,
    param_slots: list[int] | None = None,
    backend: str = "statevector",
) -> np.ndarray:
    out, _ = evaluate_batch(
        template_plain, template_save, input_params, theta_params,
        X=x[None, :], theta=theta, param_slots=param_slots, backend=backend,
    )
    return out[0]


def shifted_expectation_batch(
    template_plain: QuantumCircuit,
    template_save: QuantumCircuit | None,
    input_params: list,
    theta_params: list,
    param_slots: list[int],
    *,
    X: np.ndarray,
    theta: np.ndarray,
    tasks: list[tuple[int, object, float]],
    backend: str = "statevector",
) -> np.ndarray:
    """Evaluate shifted circuits for many (sample, parameter, ±delta) tasks.

    ``tasks`` entries are (row_index, Parameter, delta). Each circuit binds row
    X[row] and the ROW-WISE theta values (theta may be (T,) shared or (B,T)
    adaptive-effective), then adds delta to that single Parameter occurrence. All
    circuits execute in ONE submission when backend='aer_statevector'; returns
    (len(tasks), N) expectations in task order.
    """
    n = template_plain.num_qubits
    exec_template = template_save if backend == "aer_statevector" else template_plain
    theta_arr = np.asarray(theta)
    base_bindings = {
        b: _make_binding(input_params, theta_params, param_slots, X[b], theta_arr,
                         theta_row=(theta_arr[b] if theta_arr.ndim == 2 else None))
        for b in {t[0] for t in tasks}}
    circuits = [
        exec_template.assign_parameters(_shift_binding(base_bindings[row], param, delta))
        for row, param, delta in tasks
    ]

    if backend == "statevector":
        out = np.empty((len(circuits), n))
        for i, c in enumerate(circuits):
            sv = Statevector.from_instruction(c)
            out[i] = z_from_probs(np.abs(sv.data) ** 2, n)
        return out

    if backend == "aer_statevector":
        result = _aer_simulator().run(circuits, shots=None).result()
        out = np.empty((len(circuits), n))
        for i in range(len(circuits)):
            probs = np.asarray(result.data(i)["probabilities"], dtype=float)
            out[i] = z_from_probs(probs, n)
        return out

    raise ValueError(f"Unknown execution backend '{backend}'")
