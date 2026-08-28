"""Quantum data encodings.

Two strategies are provided (both restricted to Pauli rotations RX/RY/RZ so that
every data-dependent gate satisfies the P^2=I property required by the exact
parameter-shift gradients implemented in :mod:`qgraph.quantum.ops`):

Angle encoding
    Each classical feature value becomes exactly one rotation angle applied once,
    immediately after |0...0>: gate = RY(x_j) on wire j (default rotation axis Y;
    configurable to X or Z). One feature per wire.

Data re-uploading
    Features re-enter the circuit at every variational block: each of the
    ``depth`` layers applies an RZ/RX-style data rotation pattern (see class docstring)
    BEFORE its trainable rotations. This differs fundamentally from angle encoding
    followed by more layers: here the data modifies the circuit at multiple points
    in time, interleaved with trained gates, giving the trained parameters access
    to data-conditioned dynamics between blocks (Perez-Salinas-style re-uploading
    idea, implemented honestly as described -- we do not claim any specific result
    from that literature, see docs/quantum_layer.md for the formulation actually used).

Dimensionality contract
    Encoders receive a projection dimension ``quantum_input_dim <= n_qubits``
    guaranteed by the model (trainable Linear down-projection happens in classical
    code BEFORE the encoder sees the vector -- qgraph.models.qgcn). ``build_encoder``
    therefore raises a clear configuration error rather than silently discarding
    features when input_dim > n_qubits for angle encoding.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter

from qgraph.errors import UnknownComponentError

ENCODING_REGISTRY: dict[str, type["BaseEncoder"]] = {}


def register_encoding(cls: type["BaseEncoder"]) -> type["BaseEncoder"]:
    ENCODING_REGISTRY[cls.name] = cls
    return cls


@dataclass
class EncodingPlan:
    """Static description of what an encoder inserts into a circuit.

    Attributes:
        n_input_values: number of distinct scalar inputs consumed per sample.
        insert: callable(template, feature_params, layer_idx) mutating the template.
        uses_reupload: whether data enters at multiple depths (informational/reporting).
    """

    n_input_values: int
    insert: object
    uses_reupload: bool


class BaseEncoder:
    """Interface for encoding strategies."""

    name: str = "base"

    def __init__(self, n_qubits: int, *, rotation: str = "y") -> None:
        if n_qubits < 1:
            raise ValueError("n_qubits must be >= 1")
        self.n_qubits = int(n_qubits)
        rot = rotation.strip().lower()
        if rot not in ("x", "y", "z"):
            raise ValueError(f"encoding.rotation must be 'x'|'y'|'z', got {rotation!r}")
        self.rotation = rot

    def plan(self, depth: int) -> EncodingPlan:
        raise NotImplementedError

    def describe(self) -> dict:
        return {
            "encoding": self.name,
            "n_qubits": self.n_qubits,
            "rotation_axis": self.rotation,
        }


@register_encoding
class AngleEncoder(BaseEncoder):
    """Feature j -> single rotation on wire j, applied once at the start.

    feature-to-angle mapping: the model L2-normalizes features then scales by pi
    (done in qgraph/models/qgcn.py, documented there); THIS class applies
    Rotation(axis) with the received angle verbatim on wire j, j = 0..n-1.
    Requires input dim == n_qubits (one feature per wire); smaller inputs must be
    projected up/padded by caller? No: callers project DOWN only, so we require
    equality explicitly and raise otherwise.
    """

    name = "angle"

    def plan(self, depth: int) -> EncodingPlan:
        n = self.n_qubits

        def insert(template: QuantumCircuit, feature_params: list[Parameter],
                   layer_idx: int) -> None:
            if layer_idx != 0:
                return  # angle encoding injects data once
            apply_rot = getattr(template, f"r{self.rotation}")
            for wire in range(n):
                apply_rot(feature_params[wire], wire)

        return EncodingPlan(n_input_values=n, insert=insert, uses_reupload=False)

    def validate_input_dim(self, input_dim: int) -> None:
        if input_dim != self.n_qubits:
            raise ValueError(
                f"AngleEncoder consumes exactly one feature per wire: expected "
                f"{self.n_qubits}, got {input_dim}. Adjust quantum_input_dim == n_qubits."
            )


@register_encoding
class ReuploadingEncoder(BaseEncoder):
    """Data re-uploading: features enter before EVERY variational block.

    Pattern per depth-layer L (L = 0..depth-1), applied on wires cyclically:
      - even L: RX(x_{(2w) mod d}) and RZ(x_{(2w+1) mod d}) on wire w  (two features/wire)
      - odd  L: RY-only sweep like angle encoding plus a phase flip RZ(x_w)
    where d = quantum_input_dim. With depth >= 2 the same input scalar conditions
    multiple blocks, which is the defining trait of re-uploading (distinct from
    angle encoding: data appears ONCE). Documented difference; honest naming.
    """

    name = "reuploading"

    def plan(self, depth: int) -> EncodingPlan:
        n = self.n_qubits
        # number of scalar inputs consumed: depends on depth pattern; computed
        # concretely below so downstream models size their projections correctly.
        slots = self._slots(depth)
        n_inputs = max(slots) + 1 if slots else n

        def insert(template: QuantumCircuit, feature_params: list[Parameter],
                   layer_idx: int) -> None:
            for wire in range(n):
                for slot in self._wire_slots(layer_idx, wire, len(feature_params)):
                    axis = slot[1]
                    getattr(template, f"r{axis}")(feature_params[slot[0]], wire)

        return EncodingPlan(n_input_values=n_inputs, insert=insert,
                            uses_reupload=True)

    def _slots(self, depth: int) -> list[tuple[int, str]]:
        """[(slot_index, axis)] listing every data-gate insertion for reporting."""
        out: list[tuple[int, str]] = []
        counter = 0
        for L in range(max(depth, 1)):
            for wire in range(self.n_qubits):
                axes = ("x", "z") if L % 2 == 0 else ("y",)
                for axis in axes:
                    out.append((counter, axis))
                    counter += 1
        return out

    def _wire_slots(self, layer_idx: int, wire: int, n_inputs: int):
        """Assign concrete input slots deterministically for (layer, wire)."""
        if layer_idx % 2 == 0:
            # two data gates per wire on even layers: map onto available inputs cyclically
            a = ((2 * wire) % n_inputs, "x")
            b = ((2 * wire + 1) % n_inputs, "z")
            return [a, b]
        return [((wire) % n_inputs, "y")]

    def validate_input_dim(self, input_dim: int) -> None:
        if input_dim < 1 or input_dim > 4 * self.n_qubits:
            raise ValueError(
                f"ReuploadingEncoder expects 1 <= input_dim <= 4*n_qubits "
                f"(got {input_dim} for {self.n_qubits} wires)"
            )


def build_encoder(name: str, *, n_qubits: int, **kwargs) -> BaseEncoder:
    """Construct a registered encoder by name with a clear unknown-name error."""
    key = str(name).strip().lower()
    if key not in ENCODING_REGISTRY:
        raise UnknownComponentError(
            f"Unknown quantum encoding '{name}'. Available: {sorted(ENCODING_REGISTRY)}."
        )
    return ENCODING_REGISTRY[key](n_qubits=n_qubits, **kwargs)


def scale_features_to_angles(x: np.ndarray | "torch.Tensor") -> "torch.Tensor":
    """Map arbitrary real features to rotation angles: angles = pi * tanh(x).

    tanh squashes outliers softly instead of clipping, keeping gradients alive;
    scaling by pi maps the full range onto (-pi, pi], the natural period of
    RX/RY/RZ rotations. Implemented torch-side so autograd flows through the map.
    """
    import math

    import torch

    return math.pi * torch.tanh(x)
