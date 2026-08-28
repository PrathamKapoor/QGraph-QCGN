"""Parameterized ansätze: trainable rotation blocks + entanglement.

Gate sequence per variational block (documented contract, used verbatim by
:cmod:`qgraph.quantum.circuit` when assembling templates):

  for each wire w:            RY(theta)          then   RZ(theta)      [ansatz 'ryrz']
      or                      RY(theta)                                  [ansatz 'ry']
  entanglement:
      'linear': CNOT chain (0,1),(1,2),...,(n-2,n-1)
      'ring'  : linear chain plus closing CNOT(n-1,0)

Blocks are repeated `depth` times. Every gate owns a distinct Qiskit Parameter so
the parameter-shift implementation can shift each occurrence independently.
Initialization: N(0, theta_init_std^2) sampled from the torch generator of the
parent model AFTER set_seed() -> reproducible via the project seed, and random
(enough symmetry breaking to avoid barren plateau dead-spots at tiny scale).
"""

from __future__ import annotations

import numpy as np
import torch
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter

from qgraph.errors import UnknownComponentError

ANSATZ_REGISTRY: dict[str, dict] = {}
ENTANGLEMENTS = ("ring", "linear")


def register_ansatz(name: str, rotations: tuple[str, ...]) -> None:
    ANSATZ_REGISTRY[name] = rotations


register_ansatz("ryrz", ("y", "z"))
register_ansatz("ry", ("y",))


def n_theta_params(ansatz: str, n_qubits: int, depth: int) -> int:
    """Number of trainable rotation angles in the whole circuit."""
    if ansatz not in ANSATZ_REGISTRY:
        raise UnknownComponentError(
            f"Unknown ansatz '{ansatz}'. Available: {sorted(ANSATZ_REGISTRY)}."
        )
    return len(ANSATZ_REGISTRY[ansatz]) * n_qubits * int(depth)


def apply_entanglement(template: QuantumCircuit, pattern: str) -> None:
    if pattern not in ENTANGLEMENTS:
        raise UnknownComponentError(
            f"Unknown entanglement '{pattern}'. Available: {list(ENTANGLEMENTS)}."
        )
    n = template.num_qubits
    for w in range(n - 1):
        template.cx(w, w + 1)
    if pattern == "ring" and n > 2:
        template.cx(n - 1, 0)


def apply_rotation_block(
    template: QuantumCircuit,
    params: list[Parameter],
    start_index: int,
    *,
    ansatz: str,
) -> int:
    """Apply one full rotation block; returns next free parameter index."""
    axes = ANSATZ_REGISTRY.get(ansatz)
    if axes is None:
        raise UnknownComponentError(
            f"Unknown ansatz '{ansatz}'. Available: {sorted(ANSATZ_REGISTRY)}."
        )
    idx = start_index
    for wire in range(template.num_qubits):
        for axis in axes:
            getattr(template, f"r{axis}")(params[idx], wire)
            idx += 1
    return idx


def init_theta(
    ansatz: str,
    n_qubits: int,
    depth: int,
    *,
    std: float = 0.1,
    seed: int | None = None,
) -> torch.Tensor:
    """Reproducible small random initialization of the trainable angle vector."""
    expected = n_theta_params(ansatz, n_qubits, depth)
    generator = torch.Generator()
    generator.manual_seed(int(seed) if seed is not None else torch.random.seed())
    values = torch.randn(expected, generator=generator) * float(std)
    values.requires_grad_(True)
    return values


def describe_ansatz(ansatz: str, entanglement: str, depth: int, n_qubits: int) -> dict:
    return {
        "ansatz": ansatz,
        "rotations_per_wire": list(ANSATZ_REGISTRY.get(ansatz, [])),
        "entanglement": entanglement,
        "depth": depth,
        "n_qubits": n_qubits,
        "n_theta": n_theta_params(ansatz, n_qubits, depth),
    }
