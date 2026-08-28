"""Dataset loading entry points.

The models never see download logic; they receive validated tensors through the
:class:`DatasetBundle` returned by :func:`load_dataset`. Downloads are explicit:
real datasets are fetched once into ``data/raw`` by ``scripts/prepare_data.py``
(or the first explicit loader call), then read from cache.
"""

from __future__ import annotations

import torch
from torch_geometric.data import Data

from qgraph.errors import UnknownComponentError
from qgraph.utils.seeding import set_seed

# ---------------------------------------------------------------------------
# Container
# ---------------------------------------------------------------------------


class DatasetBundle:
    """Uniform container handed to training/evaluation code.

    Attributes:
        task: 'node_classification' or 'graph_classification'.
        name: registry name of the dataset.
        source: human-readable provenance string (source of the real data or 'synthetic').
        split_method: how train/val/test splits were produced (documented honestly).
        data: for node tasks, a single PyG Data with x/edge_index/y/3 masks.
              for graph tasks, a list of PyG Data with graph-level labels.
        num_classes: declared class count (max observed label + 1).
    """

    def __init__(
        self,
        *,
        task: str,
        name: str,
        source: str,
        split_method: str,
        data: Data | list[Data],
        num_classes: int,
    ) -> None:
        self.task = task
        self.name = name
        self.source = source
        self.split_method = split_method
        self.data = data
        self.num_classes = num_classes


# ---------------------------------------------------------------------------
# Real datasets (explicit downloads into cfg['root'])
# ---------------------------------------------------------------------------


def load_cora(cfg: dict) -> DatasetBundle:
    """Cora citation network via Planetoid. Canonical 'public' train/val/test masks."""
    from torch_geometric.datasets import Planetoid

    root = str(cfg.get("root", "data/raw"))
    dataset = Planetoid(root=root, name="Cora", split="public")
    data = dataset[0]
    # Sanity-assert the public split contract on load rather than assume it.
    if not all(getattr(data, m, None) is not None for m in ("train_mask", "val_mask", "test_mask")):
        raise RuntimeError("Planetoid public split did not provide masks")
    return DatasetBundle(
        task="node_classification",
        name="cora",
        source="Planetoid/Cora (citation network; Yang et al. 2016 public split file distributed with PyG)",
        split_method="canonical Planetoid 'public' split",
        data=data,
        num_classes=int(dataset.num_classes),
    )


def load_mutag(cfg: dict) -> DatasetBundle:
    """MUTAG molecular graphs via TUDataset; seeded random holdout split.

    MUTAG ships no canonical train/val/test assignment that PyG exposes uniformly;
    the split used here is a *seeded random holdout* with fractions from config and
    is recorded verbatim in experiment outputs so results are reproducible.
    """
    from torch_geometric.datasets import TUDataset

    root = str(cfg.get("root", "data/raw"))
    dataset = TUDataset(root=root, name="MUTAG")
    graphs = [dataset[i] for i in range(len(dataset))]
    num_classes = int(dataset.num_classes)

    val_frac = float(cfg.get("validation_split", 0.2))
    test_frac = float(cfg.get("test_split", 0.2))
    seed = int(cfg.get("split_seed", 42))

    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(graphs), generator=generator)
    n_test = max(1, int(test_frac * len(graphs)))
    n_val = max(1, int(val_frac * len(graphs)))
    test_idx = set(perm[:n_test].tolist())
    val_idx = set(perm[n_test : n_test + n_val].tolist())

    # Splits are expressed as index lists carried alongside the bundle via attribute
    # masks computed at batch assembly time by the training loops.
    bundle = DatasetBundle(
        task="graph_classification",
        name="mutag",
        source="TUDataset/MUTAG (molecular mutagenicity graphs)",
        split_method=f"seeded random holdout (seed={seed}, val={val_frac}, test={test_frac})",
        data=graphs,
        num_classes=num_classes,
    )
    bundle.split_indices = {
        "test": sorted(test_idx),
        "val": sorted(val_idx),
        "train": sorted(set(range(len(graphs))) - test_idx - val_idx),
    }
    return bundle


# ---------------------------------------------------------------------------
# Synthetic datasets (offline tests / smoke runs only)
# ---------------------------------------------------------------------------


def load_synthetic_node(cfg: dict) -> DatasetBundle:
    from qgraph.data.synthetic import make_synthetic_node_data

    seed = int(cfg.get("split_seed", cfg.get("seed", 0)) or 0)
    data = make_synthetic_node_data(
        n_nodes=int(cfg.get("n_nodes", 60)),
        feature_dim=int(cfg.get("feature_dim", 5)),
        n_classes=int(cfg.get("n_classes", 3)),
        validation_split=float(cfg.get("validation_split", 0.2)),
        test_split=float(cfg.get("test_split", 0.2)),
        seed=seed,
    )
    return DatasetBundle(
        task="node_classification",
        name="synthetic_node",
        source="synthetic (random attributed ER graph generated locally)",
        split_method=f"deterministic seeded random holdout (seed={seed})",
        data=data,
        num_classes=int(cfg.get("n_classes", 3)),
    )


def load_synthetic_graph(cfg: dict) -> DatasetBundle:
    from qgraph.data.synthetic import make_synthetic_graph_list

    seed = int(cfg.get("split_seed", cfg.get("seed", 0)) or 0)
    graphs = make_synthetic_graph_list(
        n_graphs=int(cfg.get("n_graphs", 12)),
        feature_dim=int(cfg.get("feature_dim", 4)),
        n_classes=int(cfg.get("n_classes", 2)),
        seed=seed,
    )
    num_classes = int(cfg.get("n_classes", 2))
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(graphs), generator=generator)
    n_test = max(1, int(0.25 * len(graphs)))
    bundle = DatasetBundle(
        task="graph_classification",
        name="synthetic_graph",
        source="synthetic (random small graphs generated locally)",
        split_method=f"seeded random holdout (seed={seed})",
        data=graphs,
        num_classes=num_classes,
    )
    test_idx = set(perm[:n_test].tolist())
    val_idx = set(perm[n_test : n_test * 2].tolist())
    bundle.split_indices = {
        "test": sorted(test_idx),
        "val": sorted(val_idx),
        "train": sorted(set(range(len(graphs))) - test_idx - val_idx),
    }
    return bundle


def load_topology_controlled_node(cfg: dict) -> DatasetBundle:
    """Stage 2 scientific control: identical features, structure-only labels."""
    from qgraph.data.synthetic import make_topology_controlled_node_data

    seed = int(cfg.get("split_seed", cfg.get("seed", 0)) or 0)
    data = make_topology_controlled_node_data(
        feature_dim=int(cfg.get("feature_dim", 3)),
        validation_split=float(cfg.get("validation_split", 0.25)),
        test_split=float(cfg.get("test_split", 0.25)),
        repeats_per_class=int(cfg.get("repeats_per_class", 6)),
        seed=seed,
    )
    return DatasetBundle(
        task="node_classification",
        name="topology_controlled_node",
        source="synthetic structural-motif control (constant features; tree vs cyclic "
               "blocks) — NOT real-world data",
        split_method=f"deterministic seeded random holdout (seed={seed})",
        data=data,
        num_classes=2,
    )


def load_topology_controlled_graph(cfg: dict) -> DatasetBundle:
    """Stage 2 graph-level control: equal-size motifs, tree vs cyclic classes."""
    from qgraph.data.synthetic import make_topology_controlled_graph_list

    seed = int(cfg.get("split_seed", cfg.get("seed", 0)) or 0)
    graphs = make_topology_controlled_graph_list(
        feature_dim=int(cfg.get("feature_dim", 3)), seed=seed)
    generator = torch.Generator().manual_seed(seed + 1)
    perm = torch.randperm(len(graphs), generator=generator)
    n_test = max(1, int(0.25 * len(graphs)))
    bundle = DatasetBundle(
        task="graph_classification",
        name="topology_controlled_graph",
        source="synthetic equal-size motif control (constant features; trees vs "
               "cyclic graphs) — NOT real-world data",
        split_method=f"seeded random holdout (seed={seed + 1})",
        data=graphs,
        num_classes=2,
    )
    test_idx = set(perm[:n_test].tolist())
    val_idx = set(perm[n_test : n_test * 2].tolist())
    bundle.split_indices = {
        "test": sorted(test_idx),
        "val": sorted(val_idx),
        "train": sorted(set(range(len(graphs))) - test_idx - val_idx),
    }
    return bundle


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

DATASET_REGISTRY = {
    "cora": load_cora,
    "mutag": load_mutag,
    "synthetic_node": load_synthetic_node,
    "synthetic_graph": load_synthetic_graph,
    "topology_controlled_node": load_topology_controlled_node,
    "topology_controlled_graph": load_topology_controlled_graph,
}


def load_dataset(dataset_cfg: dict) -> DatasetBundle:
    """Load a registered dataset by name from its config subdict.

    Raises :class:`UnknownComponentError` listing available datasets for unknown names.
    """
    name = str(dataset_cfg.get("name", "")).lower()
    if name not in DATASET_REGISTRY:
        raise UnknownComponentError(
            f"Unknown dataset '{name}'. Available: {sorted(DATASET_REGISTRY)}. "
            f"To add one, register a loader in qgraph/data/loaders.py."
        )
    bundle = DATASET_REGISTRY[name](dataset_cfg)
    expected_task = dataset_cfg.get("task")
    if expected_task and expected_task != bundle.task:
        raise UnknownComponentError(
            f"Dataset '{name}' provides {bundle.task} but config requested {expected_task}"
        )
    return bundle
