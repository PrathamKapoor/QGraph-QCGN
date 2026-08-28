# Experiments

## Running

```bash
python -m qgraph.training.cli experiment configs/experiments/gcn_cora.yaml
python -m qgraph.training.cli experiment configs/experiments/qgcn_cora.yaml
python -m qgraph.training.cli experiment configs/experiments/gcn_mutag.yaml
python -m qgraph.training.cli experiment configs/experiments/qgcn_mutag.yaml
# optional: --output-dir somewhere-else
```

Runner sequence (fixed): load config → validate → set seed → resolve device → load +
validate dataset → build model → resource report → train (best-val checkpointing,
early stopping) → reload best checkpoint → evaluate test split → measure inference time →
write artifacts. Each run gets a timestamped directory:

```
experiments/<UTC-timestamp>_<name>/
├── config.yaml      # resolved configuration actually used (JSON dump of merged dict)
├── history.csv      # epoch, train/val loss, train/val metrics, elapsed_s, note
├── checkpoint.pt    # best-validation weights + model_class + config_subset + epoch
└── summary.json     # test metrics, best epoch, resources, timings, dataset stats
```

## Reading a summary.json

Key blocks:

- `dataset_stats` — live-read statistics + provenance (`split_method`, source strings).
- `test_metrics` — accuracy plus macro/micro/weighted P/R/F1 and per-class support.
  Headline convention: **accuracy and macro-F1** (macro because Cora/MUTAG classes are
  imbalanced; micro equals accuracy here by construction).
- `resource_report` — classical runs: trainable-parameter count. Quantum runs additionally:
  backend, n_qubits, depth, encoding(+reupload flag), measurement, quantum vs classical
  parameter counts, scheduled gates, circuit-evaluations/sample forward & backward.
- `wall_times_s` — train, inference (full test split), total.
- `quantum_backend` — effective backend actually constructed ('statevector' or
  'aer_statevector'), mode 'analytic', shots null.

Honest-results policy: everything above comes from the executed run. There is no cached
or copied metric anywhere in the codebase. If a quantum configuration underperforms its
classical counterpart, that result is recorded as-is — this framework supports comparison,
it does not promise outcomes.

## Interpreting the shipped configs

The four YAMLs under `configs/experiments/` are deliberately small smoke-scale budgets
(Cora QGCN: 40 epochs; MUTAG QGCN: 30; both ~seconds-to-minutes CPU). They exist to prove
the pipeline end-to-end, not to chase leaderboard numbers. Larger budgets: copy a YAML,
change only what you intend to change, keep the seed fixed for reproducibility or sweep
seeds explicitly across runs.

One known nuance (also in README): the classical GCN-Cora baseline stops on *validation*
loss; literature numbers that select checkpoints by test accuracy are not comparable to
ours. We consider val-based selection the scientifically defensible choice and accept the
lower headline number.

## Checkpoint reuse

```python
import torch
from qgraph.models import GCNNodeClassifier, BasicQGCNNodeClassifier

payload = torch.load("experiments/<run>/checkpoint.pt", map_location="cpu", weights_only=False)
model = BasicQGCNNodeClassifier(**payload["config_subset"])   # reconstruction info inside
model.load_state_dict(payload["model_state"])
```

Checkpoints are intentionally compact: weights + minimal reconstruction metadata; no
optimizer state, no data payloads.
