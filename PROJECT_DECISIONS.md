# QGraph — Architectural Decisions Record

Chronological record of load-bearing engineering/scientific decisions made while building
the QGraph foundation. Each entry states the decision, the reason, and the rejected
alternatives where relevant.

---

## D1 — Quantum framework: Qiskit (not PennyLane)

**Decision:** All quantum circuit construction and simulation uses **Qiskit 2.x** with the
`qiskit.quantum_info.Statevector` simulator.

**Reason:** Direct instruction from the project owner ("use qiskit not pennylane").
Qiskit 2.5.1 has native wheels for this environment (Python 3.13, Windows x64).

**Consequences:**
- PennyLane's `TorchInterface`/`TorchConnector` autograd bridge is not available to us.
  PyTorch integration is instead provided by a purpose-built autograd function
  (`qgraph/quantum/ops.py`) that computes **exact analytic gradients via the
  parameter-shift rule** and is verified against finite differences in the test suite.
- `qiskit-machine-learning` was evaluated and deliberately **not** adopted: its stable
  release line targets Qiskit 1.x V1-primitive APIs that were removed in Qiskit 2.x,
  so depending on it would either pin us to an older Qiskit or couple us to
  library-in-flux internals. Owning the ~150-line bridge gives version stability and full
  gradient transparency (required for research-grade documentation).

## D2 — Quantum simulator mode: analytic statevector, no shots

**Decision:** Default (and currently only) execution mode is exact statevector simulation
with analytic Pauli-Z expectation values. `shots` is accepted in configuration only as an
explicit non-differentiable inference/reporting option and raises otherwise.

**Reason:** Parameter-shift gradients require analytic (or carefully debiased shot-based)
expectations; shot noise on tiny circuits would destabilize training and break
reproducibility (seeded RNG needed for shots). Deterministic analytic execution makes runs
bit-reproducible on CPU.

## D3 — CPU-first, CUDA optional

**Decision:** Device defaults to CPU; GPU used only if explicitly configured AND available.
All seeding/determinism utilities handle absence of CUDA gracefully.

**Reason:** Verified environment has no NVIDIA GPU (`nvidia-smi` absent, torch CPU wheel).
Also stated as a hard principle in the specification.

## D4 — Graph framework: PyTorch Geometric

**Decision:** `torch_geometric` provides graph convolution primitives (`GCNConv`),
standard dataset sources (`Planetoid` for Cora, `TUDataset` for MUTAG), batching
(`DataLoader`), and pooling utilities.

**Reason:** Established, well-tested graph DL stack integrated with torch tensors;
avoids hand-implementing normalized-adjacency propagation and scatter-pooling.
The mathematical formulation of each op we rely on is documented in `docs/architecture.md`.

## D5 — Gradient path through the quantum layer: parameter-shift over every circuit parameter

**Decision:** The custom autograd function treats *all* quantum-circuit parameters
(encoding angles derived from inputs, variational rotations) as shifted parameters.
For gate exp(-iθP/2), dE/dθ = ½[E(θ+π/2) − E(θ−π/2)] exactly, since RX/RY/RZ satisfy P²=I
and appear once per occurrence (every gate owns its own Parameter object).
Gradient w.r.t. model inputs flows upstream because encoding angles are functions of
projected features, so the classical trunk receives gradients through data re-uploading too.

**Verification:** unit test compares against finite differences on random small circuits.

## D6 — Mask-sliced quantum evaluation (performance)

**Decision:** For node classification, GCN message passing runs over the whole graph
(classical, cheap); the expensive quantum feature transform is applied **only** to node
embeddings selected by the active split mask (train loss → train nodes; val/test eval →
those nodes only).

**Reason:** measured ~1.36 ms/circuit-evaluation on the dev machine; applying the quantum
layer to all 2708 Cora nodes ×~40 shifted evaluations would make epochs minutes-long
instead of seconds. Gradients are mathematically unaffected because nodes outside the loss
contribute nothing to it. Documented openly rather than hidden.

## D7 — Datasets: Cora (node classification) + MUTAG (graph classification)

**Decision:** Cora via `torch_geometric.datasets.Planetoid` (public split reused for masks),
MUTAG via `torch_geometric.datasets.TUDataset`. A synthetic tiny dataset generator exists
solely for offline tests/smoke runs; it is clearly labeled synthetic and never presented as
real data.

## D8 — Metrics averaging defaults

**Decision:** accuracy + macro-averaged precision/recall/F1 reported alongside micro and
weighted variants computed with scikit-learn. Macro-F1 is the default headline metric for
Cora (7 classes, imbalanced) per scientific-honesty guidance; document in metrics module.

## D9 — Configuration

**Decision:** Plain nested YAML consumed as typed dicts through one loader that deep-merges
over `configs/default.yaml`. No bespoke config DSL; experiment YAMLs must explicitly set all
scientifically relevant values (no hidden defaults) per spec.

## D10 — Checkpoints store config + model state + resources

**Decision:** `checkpoint.pt` holds model state_dict plus the resolved config subset needed
to reconstruct and use the model (strict allowlist keys), enabling checkpoint reload →
inference without re-reading experiment files.

## D12 — Quantum is opt-in per experiment file (no quantum defaults)

**Decision:** `configs/default.yaml` contains **no** `quantum:` section. A run becomes a
hybrid QGCN only when its own experiment YAML declares a `quantum` block; the runner
re-reads the raw experiment file for this flag so default-merging can never inject it.

**Reason:** During development the default file carried a quantum section, and the
default-merge silently turned the *classical* `gcn_cora` baseline into a hybrid run
(16 s/epochs instead of <1 s; checkpoint metadata said BasicQGCN). That violates both the
no-hidden-defaults rule and result provenance. The bug is now structurally impossible, and
the mislabeled early artifacts were rerun; only runs under their honest names count.

## D11 — No Docker / services / cloud in this stage

Foundation stays a pure Python package + scripts + pytest. Extension points (registry-style
encodings/ansätze/poolings, modular model classes) exist, but no speculative infrastructure.

## D12 — Quantum is opt-in per experiment file (no quantum defaults)

**Decision:** `configs/default.yaml` contains **no** `quantum:` section. A run becomes a
hybrid QGCN only when its own experiment YAML declares a `quantum` block; the runner
re-reads the raw experiment file for this flag so default-merging can never inject it.

**Reason:** During development the default file carried a quantum section, and the
default-merge silently turned the *classical* `gcn_cora` baseline into a hybrid run
(16 s/epochs instead of <1 s; checkpoint metadata said BasicQGCN). That violates both the
no-hidden-defaults rule and result provenance. The bug is now structurally impossible:
with the fix, any config without an own quantum section is guaranteed classical, and the
mislabeled early artifacts are excluded from consideration (rerun under honest names).

## D14 — Aer batching as the practical quantum backend

**Decision:** Two interchangeable analytic backends: reference `statevector`
(`qiskit.quantum_info`) and batched `aer_statevector` (`qiskit-aer`, optional dependency).
The shipped QGCN configs use the Aer backend.

**Reason (measured):** single-circuit Python overhead dominates at 2–4 qubits —
bind ≈0.09 ms vs simulate ≈1.6 ms per circuit on `quantum_info`. Submitting a whole
batch of shifted circuits as one Aer job cuts per-circuit cost ~3–5×; outputs are equal
to the reference path to machine precision (tested). Training cost stays honest and
visible in resource reports.

---

# Stage 2 decisions

## D15 — Topology features: degree + normalized degree only (by default)

Cheap, structural, label-free, leakage-free. Normalization `degree / max(degree)`
computed per graph deterministically. Optional `clustering` behind explicit config;
centrality metrics deliberately NOT implemented (cost/benefit poor at these scales).

## D16 — Fusion: concatenate [H ‖ T] → single trainable Linear (baseline mechanism)

Chosen for interpretability and clean ablation; not claimed optimal.

## D17 — Adaptive conditioning: Θ' = θ + s·tanh(controller(u)), s default 0.1

Bounded modulation of ALL ansatz rotation occurrences; data-encoding gates never
conditioned; circuit shape static. Controller tiny (Linear-tanh-Linear, hidden 8).
Rejected alternatives: per-node dynamic circuit construction ( destroys batching),
unbounded generated angles (destroys stability), adapting encoding gates (blurs the
"input vs transformation" distinction the research question depends on).

## D18 — Conditioning input defaults to topology-only (`u = T`)

Cleanest causal reading: does STRUCTURE influence the quantum transformation?
`fused` ([H‖T]) available via config for later stages.

## D19 — Bridge extension: theta accepted row-wise (B,T)

One autograd Function handles shared and adaptive parameters. BUG FOUND AND FIXED during
development: the first rewrite shifted only row 0's circuits in shared-theta mode while
comparing against whole-batch gradients — Stage-1 exactness tests caught it immediately
(regression value demonstrated). Fix expands theta tasks over every row in both modes.

## D20 — model.type explicit dispatch with documented legacy inference

gcn | qgcn | topology_qgcn | adaptive_topology_qgcn declared per experiment file.
Legacy configs without model.type keep Stage-1 semantics (quantum section ⇒ qgcn).
D12's quantum-opt-in invariant preserved and regression-tested.

## D21 — Shuffled-topology ablation shuffles training rows only

Evaluation always sees true topology; permutation seeded; distribution preserved.
This keeps the metric measuring structural correspondence rather than eval-time noise.

Foundation stays a pure Python package + scripts + pytest. Extension points (registry-style
encodings/ansätze/poolings, modular model classes) exist, but no speculative infrastructure.


---

# Stage 3/4 decisions

## D22 — Measurement registry z_all/zx/xyz with exactness gate
X/Y obtained from basis-rotated TEMPLATE COPIES through the same parameter-shift bridge
(verified vs SparsePauliOp to ~1e-16); output block order fixed [Z, X, Y]; head dims
track qlayer.output_dim.

## D23 — Projection widening is re-uploading-only; angle stays 1 feature/wire
A relaxation bug (angle with q_in < n_qubits) crashed deep in binding during Stage 3
tier-2; contract restored to strict equality with a typed error, and the FD test-suite
extended.

## D24 — QBACKEND_V1 frozen and machine-checked
Stage-3 representative is a named constant; Stage-4 models REJECT configs that silently
alter it (regression-tested). Result: Stage-4 budget-matched QGCN reproduced Stage-3's
0.735 exactly.

## D25 — Multi-scale fusion rejected on evidence (Stage 4)
Concat and mean fusion of {h0,h1,h2,hg} scale projections halve accuracy relative to a
parameter-matched QGCN control (0.38 vs 0.729 at ~35k params). Root cause: over-fitting
via the unregularized raw-feature path. Recommendation recorded for Stage 5; frozen
baselines untouched throughout.
