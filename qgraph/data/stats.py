"""Dataset statistics and inspection helpers.

All numbers are read from the actually loaded tensors — statistics are never hardcoded.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import torch
from torch_geometric.data import Data


def _label_distribution(y: torch.Tensor) -> dict[str, int]:
    counts = Counter(int(v) for v in y.tolist())
    return {str(cls): int(counts[cls]) for cls in sorted(counts)}


def describe_node_data(data: Data) -> dict[str, Any]:
    """Return a plain-dict statistical description of a node-classification dataset."""
    n_nodes, feature_dim = data.x.shape
    n_edges = int(data.edge_index.shape[1])
    n_classes = int(data.y.max()) + 1
    deg = torch.bincount(data.edge_index[0], minlength=n_nodes).float()
    return {
        "task": "node_classification",
        "n_nodes": int(n_nodes),
        "n_edges_stored": n_edges,
        "note_edges": "edge_index stores both directions for undirected graphs",
        "feature_dim": int(feature_dim),
        "num_classes_observed": n_classes,
        "label_distribution": _label_distribution(data.y),
        "split_sizes": {
            "train": int(data.train_mask.sum()),
            "val": int(data.val_mask.sum()),
            "test": int(data.test_mask.sum()),
        },
        "average_degree_undirected": round(float(deg.sum() / 2 / n_nodes), 4),
    }


def describe_graph_dataset(graphs: list[Data]) -> dict[str, Any]:
    """Return a plain-dict statistical description of a graph-classification dataset."""
    if not graphs:
        raise ValueError("Cannot describe an empty graph list")
    feature_dim = int(graphs[0].x.shape[1])
    ys = torch.stack([g.y.reshape(()) for g in graphs])
    n_nodes = sum(int(g.x.shape[0]) for g in graphs)
    n_edges = sum(int(g.edge_index.shape[1]) for g in graphs)
    return {
        "task": "graph_classification",
        "n_graphs": len(graphs),
        "n_nodes_total": n_nodes,
        "n_edges_stored_total": n_edges,
        "feature_dim": feature_dim,
        "num_classes_observed": int(ys.max()) + 1,
        "label_distribution": _label_distribution(ys),
        "avg_nodes_per_graph": round(n_nodes / len(graphs), 4),
    }


def format_stats(stats: dict[str, Any]) -> str:
    """Human-readable block for CLI output; keys are printed as-is."""
    lines: list[str] = []
    width = max((len(str(k)) for k in stats), default=0)
    for key, value in stats.items():
        if isinstance(value, dict):
            lines.append(f"{str(key).ljust(width)} :")
            inner_w = max((len(str(k)) for k in value), default=0)
            for ik, iv in value.items():
                lines.append(f"    {str(ik).ljust(inner_w + 4)}{iv}")
        else:
            lines.append(f"{str(key).ljust(width)} : {value}")
    return "\n".join(lines)
