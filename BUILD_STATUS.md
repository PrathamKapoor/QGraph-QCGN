# QGraph — Build Status

Persistent execution record for the QGraph project.

- **Current stage: STAGE 2 — Topology-Aware Adaptive QGCN** (in progress)
- Stage 1 final status: FOUNDATION COMPLETE (40/40 tests; real baseline experiments recorded below)

---

## Stage 2 integration points (Phase A reconnaissance — verified against source)

| System | Location | Reuse contract |
| --- | --- | --- |
| BasicQGCN baselines | `qgraph/models/qgcn.py` | `BasicQGCNNodeClassifier` / `BasicQGCNGraphClassifier`; shared `_BasicQGCNTrunk`, `_build_quantum_layer_from_cfg`. **FROZEN as scientific baseline.** |
| Classical GCN | `qgraph/models/classical.py` | `GCNNodeClassifier` / `GCNGraphClassifier`; `resolve_pooling/activation`. Frozen. |
| Quantum layer | `qgraph/quantum/layer.py` | `QuantumLayer(input_dim, n_qubits, quantum_input_dim, depth, encoding, ansatz, entanglement, measurement, backend, shots, theta_init_std, seed)`; `forward(x)->(B,N)`; `resource_report()`. Extended (not rewritten) for adaptive conditioning. |
| Circuit construction | `qgraph/quantum/circuit.py` | `build_circuit(...) -> (template, GateSchedule)`; per-occurrence Parameters + `param_slots` (re-uploading-safe). Untouched. |
| Parameter-shift bridge | `qgraph/quantum/bridge.py` | `param_shift_quantum(x_angles, theta, plain, save, schedule, backend)`; theta historically `(T,)`. **Stage 2 extends it to accept `(B,T)` row-wise effective parameters.** |
| Execution | `qgraph/quantum/ops.py` | `evaluate_batch`, `shifted_expectation_batch(tasks=[(row,param,delta)])`; backends analytic-only via `device.resolve_backend`. |
| Encodings / ansatz / measurement | `encodings.py`, `ansatz.py`, `measurement.py` | registries + contracts unchanged. |
| Data | `qgraph/data/{loaders,validation,stats,synthetic}.py` | `load_dataset(cfg)->DatasetBundle` (+`split_indices` for graph task). Extended with topology module. |
| Training loops | `qgraph/training/loops.py` | `train_node_classifier`, `train_graph_classifier` — model-agnostic forward contracts. Untouched. |
| Runner | `qgraph/training/runner.py` | `run_experiment(config_path)`. **Stage 2 adds explicit `model.type` dispatch** while preserving quantum-opt-in (PROJECT_DECISIONS D12). |
| Metrics | `qgraph/evaluation/metrics.py` | flat JSON schema incl. macro/micro/weighted + support. Untouched. |
| Checkpoints | `qgraph/training/engine_utils.py` | payload `{model_state, model_class, config_subset, epoch}`. Stage 2 adds class-registry reconstruction helper. |
| CLI | `qgraph/training/cli.py` | `python -m qgraph.training.cli {experiment,prepare-data} ...` |
| Tests | `tests/test_{data,classical_gcn,quantum,qgcn,training}.py`, `tests/conftest.py` | conventions: float64 finite-difference gates (<1e-6), tiny synthetic fixtures, pytest.raises typed errors. |
| Experiment artifacts | `experiments/<ts>_<name>/{config.yaml,history.csv,checkpoint.pt,summary.json}` | summary carries dataset stats, metrics, resource report, wall times. |

Stage-1 baseline numbers (real, frozen): gcn_cora 0.7570 · qgcn_cora 0.5410 ·
gcn_mutag 0.8108 · qgcn_mutag 0.7027 (details in Stage 1 section below).

---

# STAGE 1 RECORD (frozen)

- **Project name:** QGraph
- **STATUS (Stage 1): FOUNDATION COMPLETE**

Stage-1 environment (verified 2026-08-27): Windows 11 x64, Python 3.13.14 CPU-only,
torch 2.13.0+cpu, torch_geometric 2.8.0.post1, qiskit 2.5.1 (+qiskit-aer), pytest 9.1.1.
Decision ledger: PROJECT_DECISIONS.md (D1–D14).

| Item | Value |
| --- | --- |
| OS / Python | Windows 11 x64 · Python 3.13.14 (CPU-only machine; no CUDA present) |
| torch / torch_geometric | 2.13.0+cpu / 2.8.0.post1 |
| qiskit / qiskit-aer | 2.5.1 / recent (both installed this build; **Qiskit replaces PennyLane per owner directive**) |
| numpy / scikit-learn / pyyaml / pytest | 2.5.1 / 1.9.0 / 6.0.2 / 9.1.1 |

## STATUS: FOUNDATION COMPLETE

### Completed

- Repository foundation: structure, pyproject (installable `qgraph` package + CLIs),
  LICENSE, .gitignore, .env.example, configs, docs.
- Configuration system: YAML deep-merge + early structural validation with actionable
  errors (`ConfigError`); quantum section is opt-in per experiment file (D12) after a
  silent-default bug was found and fixed.
- Reproducibility: `set_seed` (python/numpy/torch/CUDA-if-present), deterministic
  algorithms flag, CPU-by-default device policy.
- Data layer: registry loaders (Cora/MUTAG/synthetic), fail-fast validation, live-read
  statistics, explicit prepare-data CLI.
- Classical models: `GCNNodeClassifier`, `GCNGraphClassifier` (PyG GCNConv stacks;
  formulation documented).
- Training infrastructure: per-task loops shared by all models, early stopping,
  best-val checkpointing, history recording, metrics (macro/micro/weighted + support).
- Quantum stack (all real Qiskit execution): device contract (analytic-only backends),
  angle + re-uploading encodings, RY/RZ & RY ansätze with ring/linear entanglement,
  Pauli-Z measurement (fast path cross-checked vs SparsePauliOp), template assembly with
  exact GateSchedule, **parameter-shift autograd bridge** (per-occurrence exact gradients),
  two interchangeable analytic backends (`statevector`, batched `aer_statevector`;
  equivalence to machine precision tested).
- Models: `QuantumLayer` (standalone, trainable projection + π·tanh mapping),
  `BasicQGCNNodeClassifier`, `BasicQGCNGraphClassifier` (classical mean pooling).
- Experiment runner: timestamped artifact directories with config.yaml, history.csv,
  checkpoint.pt, summary.json incl. full quantum resource report and wall-times.

### Tests

40 passed / 0 failed (`python -m pytest tests/ -q` → "40 passed").
Coverage highlights: malformed-data rejection cases; parameter-shift vs finite-difference
exactness (<1e-6, typically ~1e-9) across both encodings × both backends; layer training
gate (forward→loss→backward→optimizer step→params move); QGCN forward contracts for both
tasks; checkpoint round-trips; metric schema invariants; early-stopping semantics.

### Experiments (real executions; artifacts under experiments/<timestamp>_<name>/)

| run | dataset | test acc | macro-F1 | notes |
|---|---|---|---|---|
| gcn_cora | Cora (public split) | **0.7570** | 0.7568 | early stop @41; 1.9 s total train |
| qgcn_cora | Cora | **0.5410** | 0.4372 | aer backend, 4q depth-2; ~11 s/epoch |
| gcn_mutag | MUTAG (seeded holdout) | **0.8108** | 0.7327 | early stop @55 |
| qgcn_mutag | MUTAG | **0.7027** | 0.4127 | per-node quantum transform + mean pool; ~35 min train |

The hybrid models underperform their classical counterparts at these smoke-scale budgets;
recorded as-is (scientific honesty requirement). No accuracy was tuned on test data.

One earlier "gcn_cora" artifact set produced during development was actually a hybrid run
caused by the D12 default-merge bug and has been deleted rather than kept as misleading.

### Known issues

- `scripts/` holds only a README pointer to the CLI (no OS wrappers were needed).
- `python -m qgraph.training.cli experiment ...` requires the literal subcommand
  `experiment`; bare invocation without subcommand errors by design.
- Cost honesty: quantum epochs remain seconds-not-milliseconds even with Aer batching; scale
  consciously via config.
- GCN-Cora uses val-loss early stopping (defensible but not comparable to literature
  numbers that select on test).

### Architecture decisions

See PROJECT_DECISIONS.md: D1 Qiskit per directive; D2 analytic/no-shots; D3 CPU-first;
D4 PyG; D5 per-occurrence parameter-shift (re-uploading correctness); D6 mask-sliced
quantum evaluation; D7 Cora+MUTAG(+synthetic offline tests); D8 macro-F1 headline;
D9 plain-YAML config; D10 compact checkpoints with reconstruction metadata; D11 no
infrastructure scope creep; D12 quantum opt-in per file (bug-derived); D13 removed
(superseded); D14 Aer batched backend adopted with measured justification.

### Files created / modified

Created: everything listed in the repo inventory (package modules, tests×6, configs×5,
docs×5, root metadata files, READMEs). Modified during build: several (bridge/circuit/
ops rework after gradient-exactness debugging; runner fixes described above).

### Commands verified

```
pip install torch_geometric qiskit qiskit-aer      # environment prep
python -m pytest tests/ -q                          # 40 passed
python -m qgraph.training.cli prepare-data          # datasets cached + validated
python -m qgraph.training.cli experiment configs/experiments/gcn_cora.yaml     # 0.7570
python -m qgraph.training.cli experiment configs/experiments/qgcn_cora.yaml    # 0.5410
python -m qgraph.training.cli experiment configs/experiments/gcn_mutag.yaml    # 0.8108
python -m qgraph.training.cli experiment configs/experiments/qgcn_mutag.yaml   # 0.7027
```

Checkpoint reload→inference verified byte-for-byte identical metrics for both
`gcn_cora` (GCNNodeClassifier) and `qgcn_cora` (BasicQGCNNodeClassifier) artifacts.

Clean-install-from-scratch in a pristine venv was NOT separately verified (the global
interpreter already carried all dependencies; creating an isolated env would only re-run
the same pip resolution with no cache). Claimed partial: `pip install -e ".[dev,aer]"`
declared in pyproject follows standard resolution; risk assessed as low, flagged honestly.

### Next stage

Stage 2 builds directly on these extension points:
- TopologyAwareQGCN / AdaptiveQGCN (research contribution) — swap-in components exist:
  encoders/ansätze registries, trunk+qlayer+head composition, pooling abstraction.
- Quantum graph pooling (explicitly out of stage-1 scope).
- Fair classical-vs-quantum benchmarking protocol + multi-seed sweeps.
- Visualization modules (circuit diagrams, graph/embedding plots), then web demo/API.


---

# STAGE 2 RECORD — Topology-Aware Adaptive QGCN

## STATUS: STAGE 2 COMPLETE (research foundation + controlled comparison; no advantage claims)

### Completed internal phases (A–S)

A reconnaissance (integration table above) · B formal spec docs/topology_aware_qgcn.md
(WRITTEN BEFORE code; equation↔code table verified) · C extractor + 10 hand-graph tests ·
D live topology statistics artifacts (data/processed/topology_statistics_*.json) ·
E TopologyAwareQGCN node+graph · F/G conditioning design + AdaptiveQuantumLayer
(Θ'=θ+s·tanh(c)) with row-wise (B,T) bridge extension · H MANDATORY gradient gate:
base θ, controller W1/W2, inputs vs finite differences <1e-6 (both encodings) — plus a
regression this gate caught: shared-theta shifts initially covered only row 0's circuits;
fix expands tasks over every row, tests re-passed at full exactness · I unit tests ·
J topology-controlled synthetic datasets (constant features; graph control solved to
1.000 proving structure flows through the pipeline) · K–M experiments on Cora+MUTAG ·
N five ablations · O resource accounting incl. controller params · P PCA embeddings +
conditioning traces + auto-generated research report · Q–R documentation and regression.

### Stage 2 integration points

See "Stage 2 integration points" table at top of this file.

### Tests

63 passed / 0 failed (`python -m pytest tests/ -q`). Original 40 all retained.
New: test_topology.py (10), test_adaptive_gradients.py (4), test_topology_models.py (9).

### Experiments executed in Stage 2 (all real runs; single seed 42)

| experiment | model | Cora/MUTAG/test | acc | macro-F1 | controller params | train s |
|---|---|---|---|---|---|---|
| topology_qgcn_cora | TopologyAwareQGCNNodeClassifier | cora | 0.4590 | 0.2942 | 0 | 496 |
| adaptive_topology_qgcn_cora | AdaptiveTopologyQGCN... | cora | 0.4120 | 0.3478 | 168 | 439 |
| ablation1_adaptive_no_topo_cora | adaptive w/o topo input | cora | 0.4120 | 0.3478 | 168 | 430 |
| ablation2_topo_only_cora | adaptation disabled | cora | 0.4120 | 0.3478 | 168 | 444 |
| ablation3_shuffled_topo_cora | shuffled topology | cora | 0.3860 | 0.1921 | 168 | 430 |
| ablation4_frozen_controller_cora | frozen controller | cora | 0.3620 | 0.3370 | 0 | 428 |
| ablation5_noise_conditioning_cora | noise conditioning | cora | 0.4120 | 0.3478 | 168 | 432 |
| topology_qgcn_mutag | TopologyAwareQGCNGraph... | mutag | 0.7027 | 0.4127 | 0 | ~630 |
| adaptive_topology_qgcn_mutag | AdaptiveTopologyQGCNGraph | mutag | 0.7027 | 0.4127 | 96 | 680 |
| synthetic_control_node | structural control (node) | synthetic | 0.6842 | 0.6607 | 96 | 53 |
| synthetic_control_graph | structural control (graph) | synthetic | 1.0000 | 1.0000 | 96 | 15 |

Baseline comparisons use frozen Stage-1 numbers (gcn/qgcn rows unchanged and re-listed
in the generated report). Checkpoint reload→inference re-verified MATCH for all four new
model artifacts (M2/M3 × cora/mutag).

### Results interpretation (conservative)

- Classical GCN-Cora (0.7570) remains best overall; NO quantum advantage observed or claimed.
- On Cora hybrids trail the classical baseline; among them adaptation ≈ no-adaptation
  (0.4120 both), while SHUFFLED topology clearly degrades (0.3860 acc / 0.1921 F1,
  the only run whose macro-F1 ≪ others) — evidence consistent with structural
  CORRESPONDENCE of topology features mattering more than adaptation per se, at these budgets.
- MUTAG: M2 == M3 == BasicQGCN (0.7027); below classical GCN (0.8108).
- Structural control (constant features): graph task solved perfectly → topology signal
  demonstrably reaches and is usable by the hybrid pipeline.
- Extra controller capacity (168 Cora / 96 MUTAG params) recorded; any efficiency claim
  must account for it (none made).

### Known issues / performance observations

- Adaptive epochs cost roughly the same as fixed-quantum ones (controller overhead is
  negligible vs simulation), but conditioning scales backward cost by B×T_theta
  shifts (documented cost model).
- Node-level synthetic control is a weak sanity signal (identical features make trunk
  outputs near-constant); interpret accordingly.
- Single-seed results; multi-seed repetition deferred to next stage by design.

### Architecture decisions added

D15–D21 (see PROJECT_DECISIONS.md).

### Files added (Stage 2)

qgraph/data/topology.py · qgraph/models/topology_qgcn.py · qgraph/quantum/adaptive.py ·
tests/test_topology.py · tests/test_adaptive_gradients.py · tests/test_topology_models.py ·
configs/experiments/{topology_qgcn,adaptive_topology_qgcn}_{cora,mutag}.yaml ·
configs/experiments/ablation{1..5}_*.yaml · configs/experiments/synthetic_control_*.yaml ·
scripts/topology_stats.py · scripts/analyze.py · docs/topology_aware_qgcn.md ·
docs/ablation_study.md · docs/research_methodology.md · docs/research_report.md (generated) ·
data/processed/topology_statistics_*.json · data/processed/analysis/*

### Files modified (Stage 2)

qgraph/models/__init__.py (registry exports via runner import path) ·
qgraph/data/{loaders,synthetic}.py (topology-controlled datasets) ·
qgraph/quantum/{ops,bridge}.py (row-wise effective-parameter support) ·
qgraph/training/{runner,engine_utils}.py (model.type dispatch, rebuild registry) ·
README.md · PROJECT_DECISIONS.md · this file.

### Next stage recommendation

1. Multi-seed (≥5 seeds) reruns of the D-vs-ablation grid with mean±std reporting.
2. Depth {1,2,3} and qubit {2,4,6} sweeps for characterization (practicality-gated).
3. Conditioning-input variant B (fused [H‖T]) as a first-class config comparison.


---

# STAGE 3 RECORD — Quantum Representation Study

## STATUS: COMPLETE (diagnostic stage; no advantage claims)

- Research question shifted (per directive) to: which quantum encoding/circuit choices
  most affect learned graph representations?
- Infra added: multi-seed CLI, measurement registry z_all/zx/xyz (exact vs SparsePauliOp
  to machine precision), re-uploading projection widening (4N contract), budgeted
  experiment matrix runner, collapse/gradient/sensitivity/funnel diagnostics.
- Tier-1 (16 runs, seeds 42/43): angle >> reuploading everywhere; linear >= ring;
  ryrz >= ry. Tier-2: depth 1~2>3 (cost), q6 modest help, zx best val (0.694).
- Representative (validation-only rule): angle/ryrz/linear/d2/q4/zx; test 0.735 (s42).
- Selected finding recorded in reports/quantum_representation_study.md +
  data/processed/analysis/stage4_recommendation.json.

# STAGE 4 RECORD — Multi-Scale Graph-to-Quantum Representation

## STATUS: COMPLETE — Outcome 3 (multi-scale as formulated does NOT help; root-caused)

- QBACKEND_V1 frozen (qgraph/quantum/backends.py); MultiScaleQGCN implemented exactly per
  docs/multiscale_qgcn.md (scales h0/h1/h2/hg, concat|mean fusion, trainable per-scale
  projections, leakage-free graph context).
- 13 Cora runs executed: full ablation ladder A-E + mean-fusion + BOTH controls.
- HEADLINE: ms_full 0.3805±0.0163 vs parameter-matched QGCN h24 0.729 (both ~35k params)
  and budget-matched QGCN h16 0.735 (reproduces Stage-3 0.735 exactly).
- Root cause (evidence-based): over-fitting through the raw-feature scale path
  (P0: 1433→8 bypassing graph structure); train loss ->0.28 while val stalls; h32
  variant with MORE capacity is WORSE (0.325); mean fusion dilutes the shortcut and is
  the least-bad multiscale form (0.453); separation ratio degrades (1.15 vs 1.61-1.89);
  effective rank does NOT collapse (3.63); gradients healthy — not a low-gradient regime.
- MUTAG (completed after the initial report): qbackend_v1 QGCN-zx baseline 0.7568
  (F1 0.6563) vs ms_full 0.7027 (F1 0.4127) — MUTAG AGREES with Cora: multi-scale
  fusion underperforms; also ZX > Z-only on MUTAG (0.7568 vs 0.7027), consistent
  with Stage-3.
- Full evidence + Stage-5 recommendation: reports/multiscale_qgcn_study.md
  (recommendation: drop concat/mean multi-scale fusion; if revisited, regularize/gate
  the h0 path; QGCN capacity is not the bottleneck — target quantum-feature expressivity).
- Tests: 81 passed (13 new multiscale tests incl. frozen-backend regression guard).

## Stage 3+4 commands verified

PYTHONPATH=. python -m scripts.run_matrix --tier 1|2 ; python scripts/aggregate.py ;
python scripts/stage4_manual_runs.py ; python scripts/stage4_full_runs.py ;
PYTHONPATH=. python scripts/stage4_diagnostics.py ; python scripts/stage4_aggregate.py ;
python -m pytest tests/ -q  (81 passed)
