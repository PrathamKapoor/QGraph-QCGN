# The Quantum Layer (Qiskit backend)

This document explains exactly where quantum computation happens, what executes, how
gradients flow, and what it costs. No hand-waving: every claim maps to code or tests.

## Where quantum computation happens

Real quantum circuits are constructed with Qiskit and simulated exactly in
`qgraph/quantum/`: templates assembled by `circuit.py`, executed numerically by
`ops.py` (either `qiskit.quantum_info.Statevector` or `qiskit_aer.AerSimulator`),
differentiated by `bridge.py`. Nothing named "quantum" falls back to classical math.

## Circuit layout (per sample)

```
|0…0⟩
  → data encoding gates            RX/RY/RZ driven by projected features
  → for L = 1..depth:
        RY(θ) RZ(θ) on every wire  (trainable; 'ry' variant: RY only)
        CNOT entanglement ladder   (ring: chain + wrap-around; linear: chain)
  → measure ⟨Z_w⟩ on every wire    → vector of N features in [-1,1]
```

Templates contain parameterized gates only; values are bound per evaluation via an
explicit `GateSchedule` (every scheduled gate records whether it consumes an input
column or a theta entry). **Every gate occurrence owns its own Parameter instance** —
this is what keeps shifted evaluations independent under re-uploading.

## Encodings (`encodings.py`)

| name | data enters | contract |
|---|---|---|
| `angle` | once, RY(x_j) on wire j | requires `input_dim == n_qubits` |
| `reuploading` | before every depth block (even blocks RX/RZ, odd blocks RY; slots cycle across wires) | 1 ≤ input_dim ≤ n_qubits |

The model supplies features via a **trainable projection** to `quantum_input_dim ≤ n_qubits`
then maps with `angles = π·tanh(h)` — dimension reduction is part of the hybrid design,
not a hidden limitation. Violating a contract raises a clear error before simulation.

## Gradients: exact parameter-shift rule

For gate exp(-iθP/2), P∈{X,Y,Z}, P²=I, appearing once:

    d⟨Z_w⟩/dθ = ½ [ ⟨Z_w⟩(θ+π/2) − ⟨Z_w⟩(θ−π/2) ]      (exact identity)

Implementation: `ParamShiftQuantumFn` (torch.autograd.Function). Trainable θ entries
shift globally per batch-row set; **data columns shift per occurrence with summed
contributions** because several distinct Parameters may derive from one input column
(re-uploading). A simultaneous multi-occurrence shift is *not* the chain rule — that bug
was caught during development by the finite-difference test and is now guarded by
`tests/test_quantum.py::test_quantum_layer_parameter_shift_exact`, which verifies both
θ- and x-gradients against central finite differences (< 1e-6 tolerance; typically ~1e-9)
for **both encodings × both backends**. Data-gradients flow onward through π·tanh and the
projection into the GCN trunk, so the whole hybrid trains end-to-end.

## Execution backends (`device.py`, `ops.py`)

| backend | mechanism | determinism | differentiable |
|---|---|---|---|
| `statevector` | qiskit Statevector per bound circuit | exact, deterministic | yes (analytic) |
| `aer_statevector` | qiskit-aer batched statevector job | exact, deterministic | yes (analytic) |

Both compute identical analytic `<Z>` (probability-vector sign sums; equivalence tested
to machine precision). Shots/noise/hardware backends are rejected at configuration time
with an explanation rather than silently misbehaving. The two template forms exist
because Aer needs a `save_probabilities()` instruction which `Statevector` refuses;
numerically they agree bit-for-bit up to float64 noise.

## Honest cost accounting

Per sample: forward = 1 circuit evaluation; backward = 2 per shifted occurrence
(trainable θ count + total data-gate occurrences). Example (Cora defaults): depth 2,
4 qubits, angle encoding → 16 trainable occurrences + 4 data occurrences ⇒ ~40 circuit
evaluations/sample in backward, at milliseconds each on CPU. Experiments record
`circuit_evals_backward_per_sample` and wall-times in `summary.json`; the runner reports
qubits/depth/backend/shots/param counts for every quantum run (spec Phase 25).

Scale discipline: resources grow as O(2^qubits) memory and O(shifted_occurrences)
evaluations — keep defaults small (the shipped configs use 4 qubits, depth 1–2) and
scale consciously through YAML.
