"""Assembles the parameterized circuit template used by :class:`QuantumLayer`.

Parameter/binding contract (consumed by qgraph/quantum/ops.py):
  - Every gate (data AND trainable) owns a distinct Qiskit ``Parameter`` instance.
  - The schedule lists, for each scheduled gate in circuit order, where its value
    comes from: ('input', j) for the j-th classical input scalar, or ('theta', k)
    for the k-th variational angle.
  - Binding always happens via explicit {Parameter: value} dicts built from the
    schedule; we never rely on Qiskit's lexicographic parameter ordering.

Circuit layout per depth layer L (L = 0..depth-1):
    [encoding gates for L] -> [trainable rotation block L] -> [entanglement L]
After the final layer no extra entanglement is appended (nothing to entangle into).
"""

from __future__ import annotations

from dataclasses import dataclass

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter

from qgraph.quantum.ansatz import ANSATZ_REGISTRY, apply_entanglement
from qgraph.quantum.encodings import AngleEncoder, BaseEncoder, ReuploadingEncoder


@dataclass
class GateSchedule:
    """Where every scheduled gate gets its value from."""

    sources: list[tuple[str, int]]     # [('input', j) | ('theta', k)] per scheduled gate
    input_params: list[Parameter]      # Parameters carrying input values (one per unique
                                       # (slot, axis) key; NOT one per slot)
    theta_params: list[Parameter]      # unique Parameters carrying trainable angles
    param_slots: list[int]             # input slot index for each entry of input_params
    n_inputs: int                      # distinct input scalars consumed per sample
    n_theta: int                       # distinct trainable angles
    uses_reupload: bool                # inputs re-enter at multiple depths
    n_gates_total: int                 # data + trainable gates (parameterized instructions)


def encoder_gate_placements(encoder: BaseEncoder, depth: int) -> list[tuple[int, str, int, int]]:
    """Single source of truth for data-gate placement: [(slot, axis, layer, wire)].

    Angle encoding: one gate per wire at layer 0; slot == wire (feature j on wire j),
    rotation axis chosen by the encoder's ``rotation`` setting.

    Re-uploading: every layer gets data gates on every wire. Even layers use two
    axes per wire (RX then RZ); odd layers use RY. Input slots are assigned by a
    running counter modulo the number of wires -- with quantum_input_dim = n_qubits
    this cycles features across wires/layers so each input conditions multiple
    blocks (the defining property of re-uploading, vs. angle encoding's single entry).
    """
    if isinstance(encoder, AngleEncoder):
        return [(w, encoder.rotation, 0, w) for w in range(encoder.n_qubits)]
    if isinstance(encoder, ReuploadingEncoder):
        placements: list[tuple[int, str, int, int]] = []
        counter = 0
        n_wires = encoder.n_qubits
        for L in range(depth):
            axes_per_wire: tuple[str, ...] = ("x", "z") if L % 2 == 0 else ("y",)
            for wire in range(n_wires):
                for axis in axes_per_wire:
                    slot = counter % n_wires
                    placements.append((slot, axis, L, wire))
                    counter += 1
        return placements
    raise TypeError(
        f"No placement rule registered for encoder {type(encoder).__name__}; "
        f"add it here so the GateSchedule stays exact."
    )


def build_circuit(
    *,
    encoder: BaseEncoder,
    depth: int,
    ansatz: str,
    entanglement: str,
) -> tuple[QuantumCircuit, GateSchedule]:
    """Create (template, schedule). Template contains only parameterized gates."""
    if depth < 1:
        raise ValueError(f"depth must be >= 1, got {depth}")
    if ansatz not in ANSATZ_REGISTRY:
        raise ValueError(f"Unknown ansatz '{ansatz}'. Available: {sorted(ANSATZ_REGISTRY)}.")

    n = encoder.n_qubits
    placements = encoder_gate_placements(encoder, depth)
    n_inputs = max((p[0] for p in placements), default=-1) + 1

    template = QuantumCircuit(n)
    sources: list[tuple[str, int]] = []

    # --- data gates -------------------------------------------------------
    # Every placement gets its OWN Parameter bound to its slot's scalar value.
    # Distinct occurrences sharing a value must remain independently shiftable for
    # exact parameter-shift gradients (a shared Parameter shifted once would move
    # all its occurrences simultaneously, which is NOT the chain rule).
    ordered_input_params: list[Parameter] = []
    param_slots: list[int] = []
    for g_idx, (slot, axis, _layer, wire) in enumerate(placements):
        p = Parameter(f"x{g_idx}_s{slot}{axis}")
        ordered_input_params.append(p)
        param_slots.append(slot)
        getattr(template, f"r{axis}")(p, wire)
        sources.append(("input", slot))

    # --- trainable blocks + entanglement ----------------------------------
    theta_params: list[Parameter] = []
    axes = ANSATZ_REGISTRY[ansatz]
    for L in range(depth):
        block_params: list[Parameter] = []
        for wire in range(n):
            for axis in axes:
                p = Parameter(f"t{L}_w{wire}_{axis}")
                block_params.append(p)
                theta_params.append(p)
        i = 0
        for wire in range(n):
            for axis in axes:
                getattr(template, f"r{axis}")(block_params[i], wire)
                sources.append(("theta", len(theta_params) - len(block_params) + i))
                i += 1
        # entangle after every block (including the last): cheap, and lets the
        # measurement see correlations built by the final block.
        apply_entanglement(template, entanglement)

    schedule = GateSchedule(
        sources=sources,
        input_params=ordered_input_params,
        theta_params=theta_params,
        param_slots=param_slots,
        n_inputs=n_inputs,
        n_theta=len(theta_params),
        uses_reupload=isinstance(encoder, ReuploadingEncoder) and depth > 1,
        n_gates_total=len(sources),
    )
    return template, schedule
