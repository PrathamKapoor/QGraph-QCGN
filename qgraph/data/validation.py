"""Structural validation of graph data before any model consumes it.

Raises :class:`qgraph.errors.DataValidationError` with actionable messages covering:
missing tensors, dimension disagreement, invalid labels, overlapping/incorrect masks,
invalid edge indices, and NaN/Inf features (unless explicitly allowed).
"""

from __future__ import annotations

import torch
from torch_geometric.data import Data

from qgraph.errors import DataValidationError


def validate_node_data(data: Data, *, n_classes: int | None = None, allow_nan: bool = False) -> None:
    """Validate a single node-classification :class:`~torch_geometric.data.Data` object."""
    n_nodes = data.x.shape[0] if data.x is not None else None

    if data.x is None:
        raise DataValidationError("Feature tensor x is missing")
    if data.edge_index is None:
        raise DataValidationError("Edge tensor edge_index is missing")
    if data.y is None:
        raise DataValidationError("Label tensor y is missing")
    for name in ("train_mask", "val_mask", "test_mask"):
        if getattr(data, name, None) is None:
            raise DataValidationError(f"'{name}' is missing; the pipeline requires all three splits")

    if data.x.dim() != 2:
        raise DataValidationError(f"x must be 2-D [nodes, features], got shape {tuple(data.x.shape)}")
    if n_nodes is not None and data.y.shape[0] != n_nodes:
        raise DataValidationError(
            f"x has {n_nodes} nodes but y has {data.y.shape[0]} labels; dimensions disagree"
        )
    if data.edge_index.dim() != 2 or data.edge_index.shape[0] != 2:
        raise DataValidationError(
            f"edge_index must be 2-D [2, E], got shape {tuple(data.edge_index.shape)}"
        )

    if not torch.is_floating_point(data.x):
        raise DataValidationError(f"x must be a float tensor, got dtype {data.x.dtype}")
    if not allow_nan and not bool(torch.isfinite(data.x).all()):
        raise DataValidationError("x contains NaN/Inf values; handle or set allow_nan=True explicitly")

    if data.edge_index.numel() > 0:
        e_min, e_max = int(data.edge_index.min()), int(data.edge_index.max())
        if e_min < 0 or e_max >= n_nodes:
            raise DataValidationError(
                f"edge_index out of range [{e_min}, {e_max}] for graph with {n_nodes} nodes"
            )

    if data.y.dtype not in (torch.int64, torch.int32):
        raise DataValidationError(f"class labels y must be integer typed, got {data.y.dtype}")
    observed = int(data.y.max()) + 1
    if n_classes is not None and observed > n_classes:
        raise DataValidationError(
            f"label value {int(data.y.max())} exceeds declared n_classes={n_classes}"
        )

    masks = {name: getattr(data, name) for name in ("train_mask", "val_mask", "test_mask")}
    for name, mask in masks.items():
        if mask.dtype != torch.bool or mask.shape[0] != n_nodes:
            raise DataValidationError(
                f"{name} must be a boolean tensor with one entry per node "
                f"(got dtype={mask.dtype}, shape={tuple(mask.shape)})"
            )
    names = list(masks)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = int((masks[names[i]] & masks[names[j]]).sum())
            if overlap:
                raise DataValidationError(
                    f"{names[i]} and {names[j]} overlap on {overlap} node(s); splits must be disjoint"
                )
    if not bool(masks["train_mask"].any()):
        raise DataValidationError("train_mask selects no nodes")


def validate_graph_dataset(
    graphs: list[Data], *, n_classes: int | None = None, allow_nan: bool = False
) -> None:
    """Validate a list of graph-level :class:`Data` samples (graph classification task)."""
    if not graphs:
        raise DataValidationError("Graph dataset is empty")
    expected_feature_dim: int | None = None
    for idx, g in enumerate(graphs):
        if g.x is None or g.y is None or g.edge_index is None:
            raise DataValidationError(f"Graph {idx} is missing x/y/edge_index")
        n = g.x.shape[0]
        if g.x.dim() != 2:
            raise DataValidationError(f"Graph {idx}: x must be [nodes, features]")
        if expected_feature_dim is None:
            expected_feature_dim = int(g.x.shape[1])
        elif int(g.x.shape[1]) != expected_feature_dim:
            raise DataValidationError(
                f"Graph {idx}: feature dim {int(g.x.shape[1])} disagrees with earlier "
                f"graphs ({expected_feature_dim})"
            )
        if g.y.numel() != 1:
            raise DataValidationError(
                f"Graph {idx}: expected exactly one graph-level label, got {tuple(g.y.shape)}"
            )
        if not allow_nan and not bool(torch.isfinite(g.x).all()):
            raise DataValidationError(f"Graph {idx}: x contains NaN/Inf values")
        if g.edge_index.numel() > 0:
            if int(g.edge_index.max()) >= n or int(g.edge_index.min()) < 0:
                raise DataValidationError(f"Graph {idx}: edge_index out of node range")
        if n_classes is not None:
            label = int(g.y)
            if label < 0 or label >= n_classes:
                raise DataValidationError(
                    f"Graph {idx}: label {label} outside declared n_classes={n_classes}"
                )
