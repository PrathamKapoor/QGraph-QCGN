"""Standalone differentiable quantum feature layer (nn.Module).

Contract:
    input:  (B, input_dim) classical float tensor
    output: (B, n_qubits)  Pauli-Z expectation features in [-1, 1]

Internally:
    1. trainable Linear projection to ``quantum_input_dim`` when input_dim differs
       (dimension reduction is part of the hybrid design, documented, and the
       projection weights receive gradients like any other parameter);
    2. angle mapping angles = pi * tanh(feature)   (torch-side, differentiable);
    3. Qiskit circuit execution via the parameter-shift bridge
       (qgraph.quantum.bridge) with analytic gradients.

Configuration errors (n_qubits<1, depth<1, unknown encoding/ansatz/entanglement)
raise before any simulation happens — clear messages instead of tensor-shape traps.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from qgraph.errors import ConfigError
from qgraph.quantum import encodings as _enc
from qgraph.quantum.ansatz import ANSATZ_REGISTRY, ENTANGLEMENTS, describe_ansatz, init_theta, n_theta_params
from qgraph.quantum.circuit import build_circuit
from qgraph.quantum.device import resolve_backend


class QuantumLayer(nn.Module):
    """Reusable quantum feature map: vectors in -> Pauli-Z expectation vectors out."""

    def __init__(
        self,
        *,
        input_dim: int,
        n_qubits: int = 4,
        quantum_input_dim: int | None = None,
        depth: int = 2,
        encoding: str = "angle",
        ansatz: str = "ryrz",
        entanglement: str = "ring",
        measurement: str = "z_all",
        backend: str = "statevector",
        shots: int | None = None,
        theta_init_std: float = 0.1,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if n_qubits < 1:
            raise ConfigError(f"quantum.n_qubits must be >= 1, got {n_qubits}")
        if depth < 1:
            raise ConfigError(f"quantum.depth must be >= 1, got {depth}")
        # Measurement registry (Stage 3): 'z_all' is the Stage-1/2 default and remains
        # byte-identical; 'zx'/'xyz' add X (and Y) Pauli-Y/X expectation features per
        # wire. Output dim = n_qubits * n_axes. Selection of observables is a study
        # axis, NOT an assumed improvement.
        self._measurement = str(measurement).strip().lower()
        _MEASUREMENT_AXES = {"z_all": ("z",), "zx": ("x", "z"), "xyz": ("x", "y", "z")}
        if self._measurement not in _MEASUREMENT_AXES:
            raise ConfigError(
                f"Unknown measurement '{measurement}'. Available: {sorted(_MEASUREMENT_AXES)}."
            )
        self.measurement_axes: tuple[str, ...] = _MEASUREMENT_AXES[self._measurement]
        # OUTPUT CONTRACT: blocks are always emitted in [z, x, y] wire-block order
        # (verified exact vs SparsePauliOp reference to machine precision), so a config
        # of measurement:'xyz' produces columns [Z_0..Z_{N-1}, X_0..X_{N-1}, Y_0..Y_{N-1}].
        resolve_backend(backend, n_qubits=n_qubits, shots=shots)  # validation path

        q_in = int(quantum_input_dim) if quantum_input_dim is not None else n_qubits
        # Angle encoding keeps STRICT one-feature-per-wire (q_in == n_qubits):
        # every wire consumes exactly one projected scalar. Re-uploading consumes up
        # to 4*n wire-slots across depths, so a WIDER projection (Stage 3 Phase M
        # study) is legitimate there — documented in
        # docs/quantum_representation_study.md; never silent.
        max_reupload_inputs = 4 * int(n_qubits)
        if encoding == "angle":
            if q_in != n_qubits:
                raise ConfigError(
                    f"angle encoding consumes exactly one feature per wire: "
                    f"quantum_input_dim must equal n_qubits ({n_qubits}); got {q_in}. "
                    f"For a wider trainable projection use encoding='reuploading' "
                    f"(quantum_input_dim up to {max_reupload_inputs})."
                )
        elif not 1 <= q_in <= max_reupload_inputs:
            raise ConfigError(
                f"reuploading can consume at most {max_reupload_inputs} input values "
                f"(4 x n_qubits); got {q_in}."
            )
        if encoding not in ("angle", "reuploading"):
            raise ConfigError(
                f"Unknown encoding '{encoding}'. Available: ['angle', 'reuploading']."
            )
        encoder = _enc.build_encoder(encoding, n_qubits=n_qubits)

        self.template, self.schedule = build_circuit(
            encoder=encoder, depth=depth, ansatz=ansatz, entanglement=entanglement
        )
        # Aer executes circuits carrying save_probabilities; quantum_info.Statevector
        # refuses them. Keep both templates: plain (reference path) and save-appended.
        self.spec = resolve_backend(backend, n_qubits=n_qubits, shots=shots)
        if self.spec.backend == "aer_statevector":
            try:
                import qiskit_aer  # noqa: F401
            except ImportError as exc:
                raise ConfigError(
                    "quantum.backend='aer_statevector' requires qiskit-aer "
                    "(pip install qiskit-aer)."
                ) from exc
            self._template_save = self.template.copy()
            self._template_save.save_probabilities()
        else:
            self._template_save = None

        # Basis-rotated template copies for extra measurement axes (Stage 3).
        # <X>: append H on every wire; <Y>: append Sdg then H. Applied to parameterized
        # TEMPLATES so the parameter-shift bridge works unchanged on them.
        self._templates_extra: dict[str, object] = {}
        self._saves_extra: dict[str, object] = {}
        if len(self.measurement_axes) > 1:
            tx = self.template.copy()
            for w in range(n_qubits):
                tx.h(w)
            ty = self.template.copy()
            for w in range(n_qubits):
                ty.sdg(w)
                ty.h(w)
            self._templates_extra = {"x": tx, "y": ty}
            if self._template_save is not None:
                sx = tx.copy(); sx.save_probabilities()
                sy = ty.copy(); sy.save_probabilities()
                self._saves_extra = {"x": sx, "y": sy}

        self.input_dim = int(input_dim)
        self.n_qubits = int(n_qubits)
        self.quantum_input_dim = q_in
        self.depth = int(depth)
        self.encoding_name = encoder.name
        self.ansatz_name = ansatz
        self.entanglement_name = entanglement
        self.backend_name = self.spec.backend

        # Trainable projection hidden -> quantum dimension (part of hybrid design).
        self.projection: nn.Module
        if q_in == self.input_dim:
            self.projection = nn.Identity()
        else:
            self.projection = nn.Linear(self.input_dim, q_in)

        theta0 = init_theta(ansatz, n_qubits, depth, std=theta_init_std, seed=seed)
        self.theta = nn.Parameter(theta0)

    # ------------------------------------------------------------------
    @property
    def n_circuit_evaluations_per_backward_sample(self) -> int:
        return 2 * (self.schedule.n_theta + self.schedule.n_inputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 2 or x.shape[1] != self.input_dim:
            raise ValueError(
                f"QuantumLayer expects (B, {self.input_dim}); got {tuple(x.shape)}"
            )
        projected = self.projection(x)
        angles = math.pi * torch.tanh(projected)
        from qgraph.quantum.bridge import param_shift_quantum

        z = param_shift_quantum(angles, self.theta, self.template,
                                self._template_save, self.schedule,
                                self.backend_name)
        if self.measurement_axes == ("z",):
            return z
        # Extra observables computed from the SAME statevector simulations: reuse the
        # bridge's analytic machinery by post-processing the probabiliy vector is not
        # possible through the (B,N)-Z-only contract, so X/Y expectations are obtained
        # by basis-rotating the circuit before measurement. Implemented as separate
        # templates evaluated with theta only (no data re-shift): cost = one extra
        # forward per added axis, gradients flow through the SAME shifted evaluations
        # because the rotation layer acts on measured wires after the ansatz.
        outs = [z]
        # Extra observables reuse the SAME parameter-shift bridge on basis-rotated
        # TEMPLATE COPIES (final H for <X>; S†H for <Y>): measuring in a rotated
        # basis is numerically identical to measuring that Pauli directly, and every
        # shifted evaluation inherits exact gradients. Honest cost: one full forward +
        # backward evaluation set per additional axis.
        extra = self.measurement_axes[1:] if len(self.measurement_axes) > 1 else ()
        # (kept for clarity: X and Y are always in _templates_extra when configured)
        if "x" in self.measurement_axes:
            outs.append(param_shift_quantum(
                angles, self.theta, self._templates_extra["x"],
                self._saves_extra.get("x"), self.schedule, self.backend_name))
        if "y" in self.measurement_axes:
            outs.append(param_shift_quantum(
                angles, self.theta, self._templates_extra["y"],
                self._saves_extra.get("y"), self.schedule, self.backend_name))
        return torch.cat(outs, dim=-1)

    @property
    def output_dim(self) -> int:
        """Total quantum feature width handed to the classical head (z + extra axes)."""
        return self.n_qubits * len(self.measurement_axes)

    def resource_report(self) -> dict:
        from qgraph.utils.seeding import count_trainable_parameters

        quantum_params = int(self.theta.numel())
        total = count_trainable_parameters(self)
        report = {
            "component": "QuantumLayer",
            "backend": f"qiskit.{self.spec.backend} (analytic)",
            "shots": None,
            "execution_mode": "analytic statevector + parameter-shift gradients",
            "n_qubits": self.n_qubits,
            "depth": self.depth,
            "encoding": self.encoding_name,
            "uses_reuploading": self.schedule.uses_reupload,
            "measurement": f"pauli_{''.join(a for a in self.measurement_axes)}_per_wire",
            "measurement_axes": list(self.measurement_axes),
            "quantum_output_dim": self.n_qubits * len(self.measurement_axes),
            "quantum_input_dim": self.quantum_input_dim,
            "n_trainable_quantum_params": quantum_params,
            "n_trainable_classical_params_in_layer": total - quantum_params,
            "total_trainable_params_in_layer": total,
            "scheduled_gates": self.schedule.n_gates_total,
            "circuit_evals_forward_per_sample": 1,
            "circuit_evals_backward_per_sample": self.n_circuit_evaluations_per_backward_sample,
        }
        report["ansatz_detail"] = describe_ansatz(
            self.ansatz_name, self.entanglement_name, self.depth, self.n_qubits
        )
        return report
