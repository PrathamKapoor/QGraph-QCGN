"""Measurements: Pauli-Z expectation values from statevectors.

Contract: ``z_expectation_vector`` returns ONE expectation per wire, i.e. a vector
in [-1, 1]^N for N qubits — this vector is the 'quantum feature' consumed by the
classical head. Selection of subsets is possible via ``wires`` but the default and
all project models use all wires (measurement='z_all').

Fast path uses the identity <Z_w> = sum_x (-1)^{bit_w(x)} P(x) on the probability
vector, avoiding observable matrix construction. The generic SparsePauliOp path is
kept for cross-checking in tests.
"""

from __future__ import annotations

import numpy as np
from qiskit.quantum_info import SparsePauliOp, Statevector


def z_expectation_vector(sv: Statevector, wires: tuple[int, ...] | None = None) -> np.ndarray:
    """<Z_w> for each requested wire (default: all wires, ascending order)."""
    probs = np.abs(np.asarray(sv.data)) ** 2
    n = sv.num_qubits
    wires = tuple(range(n)) if wires is None else wires
    basis = np.arange(2**n)
    out = np.empty(len(wires), dtype=float)
    for i, w in enumerate(wires):
        sign = 1.0 - 2.0 * ((basis >> w) & 1)
        out[i] = float(sign @ probs)
    return out


def z_expectation_generic(sv: Statevector, wire: int) -> float:
    """Reference path via SparsePauliOp; used to validate the fast path in tests."""
    label = ["I"] * sv.num_qubits
    label[sv.num_qubits - 1 - wire] = "Z"  # qiskit little-endian label order
    op = SparsePauliOp.from_list([("".join(label), 1.0)])
    return float(sv.expectation_value(op).real)
