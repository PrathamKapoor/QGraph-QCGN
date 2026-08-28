"""Synthetic datasets.

These generators exist ONLY so that unit tests and smoke runs work offline and fast.
They are clearly labeled synthetic everywhere they appear; project documentation and
experiment outputs never present them as real benchmark datasets.
"""

from __future__ import annotations

import torch
from torch_geometric.data import Data


def _erdos_renyi_edges(n_nodes: int, edge_prob: float, generator: torch.Generator) -> torch.Tensor:
    """Sample an undirected Erdős–Rényi edge set; returns edge_index (2, E) both directions."""
    if n_nodes < 1:
        raise ValueError("n_nodes must be >= 1")
    rows, cols = [], []
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            if torch.rand((), generator=generator).item() < edge_prob:
                rows += [i, j]
                cols += [j, i]
    edge_index = torch.tensor([rows, cols], dtype=torch.long)
    return edge_index


def make_synthetic_node_data(
    *,
    n_nodes: int = 60,
    feature_dim: int = 5,
    n_classes: int = 3,
    validation_split: float = 0.2,
    test_split: float = 0.2,
    edge_prob: float = 0.15,
    seed: int = 0,
) -> Data:
    """Small random attributed graph for offline tests."""
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn((n_nodes, feature_dim), generator=generator)
    y = torch.randint(0, n_classes, (n_nodes,), generator=generator)
    edge_index = _erdos_renyi_edges(n_nodes, edge_prob, generator)

    perm = torch.randperm(n_nodes, generator=generator)
    n_test = max(1, int(test_split * n_nodes))
    n_val = max(1, int(validation_split * n_nodes))
    test_idx = perm[:n_test]
    val_idx = perm[n_test : n_test + n_val]
    train_idx = perm[n_test + n_val :]
    if len(train_idx) == 0:
        raise ValueError("Split leaves no training nodes; reduce splits or grow n_nodes")

    def mask_from(idx: torch.Tensor) -> torch.Tensor:
        m = torch.zeros(n_nodes, dtype=torch.bool)
        m[idx] = True
        return m

    return Data(
        x=x,
        edge_index=edge_index,
        y=y,
        train_mask=mask_from(train_idx),
        val_mask=mask_from(val_idx),
        test_mask=mask_from(test_idx),
    )


def make_synthetic_graph_list(
    *,
    n_graphs: int = 12,
    min_nodes: int = 6,
    max_nodes: int = 12,
    feature_dim: int = 4,
    n_classes: int = 2,
    seed: int = 0,
) -> list[Data]:
    """Tiny collection of random attributed graphs for offline graph-classification tests."""
    generator = torch.Generator().manual_seed(seed)
    graphs: list[Data] = []
    for g in range(n_graphs):
        n_nodes = int(torch.randint(min_nodes, max_nodes + 1, (1,), generator=generator))
        x = torch.randn((n_nodes, feature_dim), generator=generator)
        edge_index = _erdos_renyi_edges(n_nodes, 0.25, generator)
        # Deterministic pseudo-task: class given by parity of the degree sequence sum.
        degrees = torch.bincount(edge_index[0], minlength=n_nodes).sum()
        y = int(degrees.item() % n_classes)
        graphs.append(Data(x=x, edge_index=edge_index, y=torch.tensor([y], dtype=torch.long)))
    return graphs


# ---------------------------------------------------------------------------
# Topology-controlled synthetic structures (Stage 2, spec §32): structural motifs
# with CONSTANT node features, so only topology can distinguish classes.
# Scientific control ONLY — never presented as real-world data.
# ---------------------------------------------------------------------------


def _motif_edge_index(kind: str) -> tuple[torch.Tensor, int]:
    if kind == "path":
        pairs = [(0, 1), (1, 2), (2, 3)]
    elif kind == "star":
        pairs = [(0, i) for i in range(1, 4)]
    elif kind == "cycle":
        pairs = [(0, 1), (1, 2), (2, 3), (3, 0)]
    elif kind == "complete":
        pairs = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    else:
        raise ValueError(f"Unknown motif kind {kind!r}")
    rows, cols = [], []
    for u, v in pairs:
        rows += [u, v]
        cols += [v, u]
    return torch.tensor([rows, cols], dtype=torch.long), 4


MOTIF_KINDS = ("path", "star", "cycle", "complete")


def make_topology_controlled_node_data(
    *,
    feature_dim: int = 3,
    validation_split: float = 0.25,
    test_split: float = 0.25,
    repeats_per_class: int = 6,
    seed: int = 0,
) -> Data:
    """One big disjoint graph built from motif blocks (path/star/cycle/complete).

    All nodes share IDENTICAL feature vectors; class labels alternate between
    {path, star} vs {cycle, complete} blocks... no — the task is binary STRUCTURE:
    label 0 blocks are trees (path/star), label 1 blocks contain cycles
    (cycle/complete). Features carry zero information; degree alone separates
    star/complete but not path/cycle — the model must use structure of its input.
    """
    generator = torch.Generator().manual_seed(seed)
    xs, eis, ys = [], [], []
    offset = 0
    blocks: list[tuple[str, int]] = []
    for rep in range(repeats_per_class):
        for cls_idx, kinds in enumerate((("path", "star"), ("cycle", "complete"))):
            for kind in kinds:
                ei, n = _motif_edge_index(kind)
                eis.append(ei + offset)
                ys.append(torch.full((n,), cls_idx, dtype=torch.long))
                # identical constant features everywhere (small per-node jitter-free)
                xs.append(torch.ones(n, feature_dim))
                blocks.append((kind, offset))
                offset += n

    x = torch.cat(xs)
    y = torch.cat(ys)
    edge_index = torch.cat(eis, dim=1)

    perm = torch.randperm(offset, generator=generator)
    n_test = max(1, int(test_split * offset))
    n_val = max(1, int(validation_split * offset))

    def mask_from(idx):
        m = torch.zeros(offset, dtype=torch.bool)
        m[idx] = True
        return m

    data = Data(x=x, edge_index=edge_index, y=y,
                train_mask=mask_from(perm[n_test + n_val:]),
                val_mask=mask_from(perm[n_test:n_test + n_val]),
                test_mask=mask_from(perm[:n_test]))
    data.motif_blocks = blocks   # provenance for interpretability traces
    return data


def make_topology_controlled_graph_list(
    *,
    feature_dim: int = 3,
    seed: int = 0,
) -> list[Data]:
    """Graph-level control set: equal-size motifs, tree vs cyclic classes.

    Every graph has exactly 4 nodes and identical constant features; class is purely
    a structural property (trees: path/star vs cycles: cycle/complete).
    """
    graphs: list[Data] = []
    for cls_idx, kinds in enumerate((("path", "star"), ("cycle", "complete"))):
        for kind in kinds * 3:      # 3 repetitions each → balanced 12-graph set
            ei, n = _motif_edge_index(kind)
            graphs.append(Data(x=torch.ones(n, feature_dim),
                               edge_index=ei,
                               y=torch.tensor([cls_idx], dtype=torch.long)))
    return graphs
