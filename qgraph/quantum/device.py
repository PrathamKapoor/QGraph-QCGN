"""Quantum execution backend configuration.

Execution model (see PROJECT_DECISIONS.md D1/D2/D5):
  - Circuit templates are plain ``qiskit.QuantumCircuit`` objects whose gates own
    distinct ``Parameter`` instances.
  - Execution binds concrete values and simulates the exact statevector with
    ``qiskit.quantum_info.Statevector`` (no shots, no sampling).
  - Gradients are computed analytically in ``qgraph.quantum.ops`` via the
    parameter-shift rule; no finite differences anywhere in training.

Only the analytic statevector backend supports differentiable training. Shot-based
backends are recognized by name so users get a clear explanation instead of a
cryptic failure, but they raise by design: shot noise would break reproducibility
and the parameter-shift gradients used throughout this project.
"""

from __future__ import annotations

from dataclasses import dataclass

from qgraph.errors import ConfigError

DIFFERENTIABLE_BACKENDS = ("statevector", "aer_statevector")
SHOT_BASED_HINTS = ("qasm", "aer_shots", "shots", "fake", "hardware", "ibm")


@dataclass(frozen=True)
class BackendSpec:
    """Validated description of how circuits will be executed."""

    backend: str          # 'statevector' | 'aer_statevector' (both analytic)
    n_qubits: int
    shots: int | None     # None => analytic expectations (differentiable)
    mode: str             # 'analytic'


def resolve_backend(
    backend: str = "statevector",
    *,
    n_qubits: int,
    shots: int | None = None,
) -> BackendSpec:
    """Validate and normalize backend settings into a :class:`BackendSpec`.

    Both supported backends are analytic (no shots) so parameter-shift gradients
    are exact; 'aer_statevector' is the batched C++ simulator from qiskit-aer.

    Raises:
        ConfigError: for unknown backends, non-positive qubits/shots values, or
            any attempt to combine shots with the differentiable pathway.
    """
    if not isinstance(backend, str):
        raise ConfigError(f"quantum.backend must be a string, got {type(backend).__name__}")
    name = backend.strip().lower()
    if n_qubits < 1:
        raise ConfigError(f"quantum.n_qubits must be >= 1, got {n_qubits}")

    if name in DIFFERENTIABLE_BACKENDS:
        if shots is not None:
            raise ConfigError(
                "shots cannot be combined with differentiable analytic backends "
                "(parameter-shift gradients require deterministic expectations). "
                "Omit quantum.shots or set it to null."
            )
        return BackendSpec(backend=name, n_qubits=int(n_qubits), shots=None, mode="analytic")

    if any(hint in name for hint in SHOT_BASED_HINTS):
        raise ConfigError(
            f"Backend '{backend}' looks shot/hardware based. Training requires an "
            f"exact-analytic backend (parameter-shift gradients assume deterministic "
            f"expectations). Available: {list(DIFFERENTIABLE_BACKENDS)}."
        )
    raise ConfigError(
        f"Unknown quantum backend '{backend}'. Available differentiable backends: "
        f"{list(DIFFERENTIABLE_BACKENDS)}."
    )
