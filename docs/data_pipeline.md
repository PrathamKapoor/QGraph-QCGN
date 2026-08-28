# Data Pipeline

Principles: downloads are **explicit** (never at import time), all structures are
validated before models see them, and every reported statistic is read from the actual
loaded tensors — dataset numbers in this project are never invented.

## Flow

```
prepare-data CLI (or first explicit load_dataset call)
        ↓  download once into data/raw/<name>/ (PyG-managed cache)
registered loader (loaders.py)          ← unknown names raise UnknownComponentError
        ↓
DatasetBundle {task, name, source, split_method, data, num_classes}
        ↓
validation.py checks                    ← DataValidationError with actionable message
        ↓
stats.describe_* → printed / stored into experiments' summary.json
```

## Datasets

| name | task | source | split |
|---|---|---|---|
| `cora` | node classification | Planetoid citation network via PyG (`data/raw/Cora`) | canonical public split from the distribution |
| `mutag` | graph classification | TUDataset molecular graphs via PyG (`data/raw/MUTAG`) | seeded random holdout (seed recorded; no canonical split exists) |
| `synthetic_node` / `synthetic_graph` | either | generated locally | seeded; tests/smoke runs only |

The bundle carries `source` and `split_method` strings that the runner stores verbatim in
each experiment's `summary.json`, so provenance is always explicit. Synthetic data is
labeled synthetic everywhere it appears and is never mixed into real-data results.

## Node-classification structure

Single `torch_geometric.data.Data`: `x [n_nodes, F]`, `edge_index [2, E]` (both
directions stored for undirected graphs), `y [n_nodes]`, boolean `train_mask`,
`val_mask`, `test_mask`. Splits must be disjoint with a non-empty train mask.

## Graph-classification structure

A list of per-graph `Data` objects each carrying exactly one graph-level label `y`;
batching uses PyG's collate (`Batch` with `data.batch` indexing nodes to graphs). Splits
are integer index lists on the bundle (`split_indices['train'|'val'|'test']`) assembled
into batches by the training loop. Node-label machinery is never reused for graph labels.

## Validation contract (`validation.py`)

Checked before any training: tensors exist; shapes agree; x is finite float
(NaN/Inf rejected unless `allow_nan=True` is passed explicitly); edge indices in range;
labels integer within declared classes; masks boolean/per-node/disjoint/train-nonempty;
graph lists homogeneous in feature dimension with one label per graph.
Violations raise `DataValidationError` describing the exact problem (e.g.
`train_mask and val_mask overlap on N node(s)`), never a downstream tensor error.

## Inspection

```bash
python -m qgraph.training.cli prepare-data --datasets cora mutag
```

prints live statistics: node/graph counts, stored edge counts, feature dimensions,
observed class counts, label distributions, split sizes, average degree (nodes task),
avg nodes per graph (graphs task).
