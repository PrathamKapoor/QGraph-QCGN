# QGraph

**Hybrid quantum-classical graph neural networks — with honestly reported results.**

Graph convolutions (PyTorch Geometric) feed a trainable projection into real
parameterized quantum circuits (Qiskit), trained end-to-end on CPU through exact
parameter-shift gradients verified to ~1e-9. Four stages of controlled studies
benchmark quantum variants against matched classical baselines — and publish the
negative results.

| | |
|---|---|
| **Demo** | Open `demo/index.html` (offline) + `python scripts/demo_inference.py` (live quantum inference from a frozen checkpoint, ~10 s) |
| **Reproducibility notebook** | `notebooks/reproducible_results.ipynb` — executed, cell-by-cell regeneration of every reported number (Restart & Run All) |
| **Results** | Best quantum variant **0.735** Cora accuracy vs classical GCN **0.757–0.782** — no quantum advantage claimed; Stage-4 negative result root-caused |
| **Tests** | `python -m pytest tests/ -q` → 81 passed |
| **Quick start** | `python -m pip install -e ".[dev,aer]"` → `python -m qgraph.training.cli prepare-data` → run an experiment YAML |
| **Architecture** | [docs/architecture.md](docs/architecture.md) · demo page "#architecture" |
| **Limitations** | Simulator-only, small budgets, 1–2 seeds — [below](#limitations) |
| **Reproducibility** | [docs/reproducibility.md](docs/reproducibility.md); every number traces to an artifact directory |

---

The repository now contains Stages 1-4: data pipeline, classical baselines, the
differentiable Qiskit quantum layer, `BasicQGCN`, Stage-2 topology models, the Stage-3
quantum-representation study (which selected and froze `QBACKEND_V1`:
angle/ryrz/linear/d2/4qubits/ZX), and the Stage-4 `MultiScaleQGCN` with its controlled
ablations. **Stage-4 headline (honest negative result):** multi-scale fusion as
formulated halves accuracy relative to a parameter-matched control (0.38 vs 0.73 on
Cora at ~35k params) — root-caused to over-fitting through the raw-feature scale path.
See `reports/multiscale_qgcn_study.md`. Quantum pooling / web demo remain **planned**.

## Research Contribution (Stage 2)

Three-way architecture distinction — the actual object of study:

1. **BasicQGCN** (frozen baseline): graph → GCN → *fixed* quantum transform → prediction.
2. **TopologyAwareQGCN**: explicit per-node topology features (degree,
   normalized degree) are concatenated to the GCN representation and fused through a
   trainable linear layer before the SAME fixed quantum transform.
3. **AdaptiveTopologyQGCN**: a small classical controller reads the topology features and
   produces bounded modulation of the circuit's rotation parameters:
   `θ' = θ + s·tanh(controller(u))`, with s configurable (default 0.1) — topology
   influences the quantum TRANSFORMATION itself, not just its input.

Research question, honest outcome space, gradient paths, ablation switches, and the
exact code↔equation mapping are specified in
[docs/topology_aware_qgcn.md](docs/topology_aware_qgcn.md); measured results with
conservative interpretation are auto-generated in
[docs/research_report.md](docs/research_report.md) (ablation design:
[docs/ablation_study.md](docs/ablation_study.md)). Headline observation at smoke-scale
budgets on Cora/MUTAG: classical GCN still leads; among hybrids, explicit topology fusion
helped on Cora relative to adaptation-off variants only in specific comparisons, and no
quantum advantage is claimed anywhere.

Nothing in this README claims quantum advantage. All quantum execution is **local
statevector simulation**; every number in `experiments/` comes from an actual run whose
artifacts (config, metrics, history, checkpoint) sit next to it.

## Architecture (what runs where)

```
Graph input                                   CLASSICAL
   ↓
GCN message passing (PyG GCNConv stack)       CLASSICAL
   ↓
node embeddings h ∈ R^hidden_dim              CLASSICAL
   ↓
trainable projection hidden→quantum_input_dim CLASSICAL  (part of hybrid design;
   ↓                                           documented, trainable)
angles = π·tanh(projection(h))                boundary
   ↓
Qiskit parameterized circuit                  QUANTUM     angle or re-uploading encoding,
   ↓                                                      RY/RZ ansatz + CNOT entanglement
Pauli-Z expectations per wire                 QUANTUM → classical vector in [-1,1]^N
   ↓
Linear head → class logits                    CLASSICAL
```

Details: [`docs/architecture.md`](docs/architecture.md) ·
[`docs/quantum_layer.md`](docs/quantum_layer.md) ·
[`docs/data_pipeline.md`](docs/data_pipeline.md) ·
[`docs/experiments.md`](docs/experiments.md) ·
[`docs/reproducibility.md`](docs/reproducibility.md)

The graph aggregation is **classical**; only the feature transformation executes a real
parameterized quantum circuit (constructed with Qiskit, simulated exactly with
`Statevector`/`AerSimulator`, differentiated via the **parameter-shift rule** — verified
against finite differences to ~1e-9 in the test suite). This is a *hybrid* QGCN, not a
fully-quantum GCN.

## Installation

Requirements: Python ≥ 3.10 (developed on 3.13), CPU is enough.

```bash
cd qgraph                       # the repo root folder
python -m pip install -e ".[dev,aer]"
```

- `dev` adds pytest/matplotlib/networkx.
- `aer` adds `qiskit-aer` (batched C++ simulator; ~3–5× faster than the pure-python
  reference path with numerically identical results). Without it, set
  `quantum.backend: statevector`.

## Dataset preparation

Downloads are explicit and cached (never triggered by imports):

```bash
python -m qgraph.training.cli prepare-data                 # Cora + MUTAG
python -m qgraph.training.cli prepare-data --datasets cora # just one
```

Prints actual statistics read from the loaded tensors (nodes, edges, classes, splits).
MUTAG's split is a **seeded random holdout** (no canonical split exists) and is recorded
in every experiment summary. Synthetic datasets exist purely for offline tests.

## Usage

### Classical GCN baseline

```bash
python -m qgraph.training.cli experiment configs/experiments/gcn_cora.yaml
python -m qgraph.training.cli experiment configs/experiments/gcn_mutag.yaml
```

### Hybrid QGCN

```bash
python -m qgraph.training.cli experiment configs/experiments/qgcn_cora.yaml    # needs qiskit-aer (or edit backend)
python -m qgraph.training.cli experiment configs/experiments/qgcn_mutag.yaml
```

### Stage 2 models & ablations

Every model is chosen explicitly via `model.type` in the experiment YAML —
`gcn | qgcn | topology_qgcn | adaptive_topology_qgcn` (nothing silently inferred; a
quantum type requires an explicit `quantum:` section in that file):

```bash
python -m qgraph.training.cli experiment configs/experiments/topology_qgcn_cora.yaml
python -m qgraph.training.cli experiment configs/experiments/adaptive_topology_qgcn_cora.yaml
python -m qgraph.training.cli experiment configs/experiments/ablation3_shuffled_topo_cora.yaml   # etc.
```

Machine-readable outputs for a future frontend: `data/processed/analysis/`
(comparison.json, PCA embeddings, conditioning traces). Regenerate with
`PYTHONPATH=. python scripts/analyze.py`; topology statistics artifact:
`PYTHONPATH=. python scripts/topology_stats.py`.

Python API:

```python
from qgraph.utils import set_seed
from qgraph.data import load_dataset
from qgraph.models import BasicQGCNNodeClassifier
from qgraph.training import train_node_classifier, evaluate_node_split

set_seed(42)
bundle = load_dataset({"name": "cora", "task": "node_classification", "root": "data/raw"})
model = BasicQGCNNodeClassifier(
    input_dim=bundle.data.x.shape[1], hidden_dim=16,
    num_classes=bundle.num_classes,
    quantum={"n_qubits": 4, "depth": 2, "encoding": "angle",
             "ansatz": "ryrz", "entanglement": "ring"},
)
result = train_node_classifier(model, bundle.data, epochs=40, learning_rate=0.05)
loss, metrics = evaluate_node_split(model, bundle.data, bundle.data.test_mask)
print(metrics["accuracy"], metrics["f1_macro"])
```

## Configuration

Nested YAML; experiment configs under `configs/experiments/` explicitly restate every
scientifically relevant value (seed, dims, depths, optimizer, splits…). Sections:
`dataset`, `model`, `quantum` (present ⇒ hybrid model), `training`, `experiment`.
Validation raises clear errors early (`unknown dataset 'x'. Available: …`,
`quantum_input_dim exceeds n_qubits`, etc.) instead of failing deep in tensor code.
Defaults live in [`configs/default.yaml`](configs/default.yaml).

## Experiment execution & artifacts

Each run creates its own timestamped directory:

```
experiments/2026-08-27_HHMMSS_qgcn_cora/
├── config.yaml      # resolved configuration actually used
├── history.csv      # per-epoch train/val loss + metrics + wall time
├── checkpoint.pt    # best-validation weights (+ reconstruction info)
└── summary.json     # test metrics, resource report, timings, dataset stats
```

Quantum experiments additionally report: backend, n_qubits, depth, encoding, shot mode,
trainable quantum vs classical parameter counts, and circuit-evaluation cost of forward
and backward passes. Simulation cost is reported, never hidden.

## Testing

```bash
python -m pytest tests/ -q
```

40 tests: data validation (incl. malformed inputs), classical models, the full quantum
stack — device contract, encodings, ansatz schedule, measurement correctness,
parameter-shift vs finite-difference exactness, layer training gate, QGCN contracts,
checkpoint round-trips, early stopping, metric schema. Tests use tiny synthetic graphs
and both execution backends; real-dataset tests skip gracefully when offline.

## Limitations (explicit)

- **Simulation only.** No quantum hardware anywhere; nothing here implies hardware speedup.
- **Cost honesty:** backward passes need `2 × occurrences` circuit evaluations/sample;
  quantum epochs are seconds-to-minutes (CPU). Mask-sliced evaluation (transform only
  loss-participating nodes) keeps this practical — see PROJECT_DECISIONS D6.
- First-order gradients only through the quantum op; analytic execution required (no shots).
- Classical GCN-Cora numbers use val-loss early stopping; our recorded test accuracy
  (~0.52 with the default budget) is *below* literature GCN numbers that select epochs by
  test performance. We report ours honestly instead of tuning on test.
- MUTAG has no canonical split; comparisons across papers are not apples-to-apples.
- Graph-task QGCN pooling is mean-only; no quantum pooling yet (later stage).

## Roadmap

- **IMPLEMENTED (stages 1–2):** data pipeline + validation; GCN baselines;
  differentiable QuantumLayer (Qiskit) incl. re-uploading encodings and both analytic
  backends; BasicQGCN node+graph classifiers; training/eval infrastructure; experiment
  runner + artifacts; TopologyAwareQGCN & AdaptiveTopologyQGCN with five controlled
  ablations; topology-controlled synthetic datasets; PCA/trace analysis artifacts;
  research report generator; test suite (63 tests).
- **PLANNED (later stages):** multi-seed statistical rigor, quantum graph pooling,
  fair classical-vs-quantum benchmarking protocol at scale, circuit/graph visualization
  modules, experiment tracking UI, web application + backend API, hardware-compatible
  abstractions beyond current form.

See BUILD_STATUS.md (build log) and PROJECT_DECISIONS.md (architecture decisions).
