"""Topology feature extraction (Stage 2 Phase C).

Contract (docs/topology_aware_qgcn.md):
    extract_topology_features(edge_index, num_nodes, features=DEFAULT_TOPOLOGY_FEATURES)
        -> torch.Tensor [num_nodes, len(features)], float32, node-order-aligned.

Default features are deliberately cheap and structural:
    degree             incident-edge count from PyG's both-directions storage
                       (= bincount of edge_index[0]); integer values.
    normalized_degree  degree / max(degree_max, 1) ∈ [0,1]; per-graph structural
                       normalization — deterministic, label-free, no cross-split leakage.

Optional (only via explicit config; not enabled by default because cost grows):
    clustering         local clustering coefficient; isolated/degree<2 nodes get 0.0
                       (0-division defined as 0.0).

Isolated nodes: degree 0, normalized degree 0, clustering 0.
"""

from __future__ import annotations

import torch

from qgraph.errors import UnknownComponentError

DEFAULT_TOPOLOGY_FEATURES = ("degree", "normalized_degree")
KNOWN_TOPOLOGY_FEATURES = ("degree", "normalized_degree", "clustering")


def resolve_topology_features(spec) -> tuple[str, ...]:
    """Normalize a config spec (string | list | None) into a validated feature tuple."""
    if spec is None:
        return DEFAULT_TOPOLOGY_FEATURES
    if isinstance(spec, str):
        spec = [spec]
    features = tuple(str(f).strip().lower() for f in spec)
    if not features:
        return DEFAULT_TOPOLOGY_FEATURES
    unknown = [f for f in features if f not in KNOWN_TOPOLOGY_FEATURES]
    if unknown:
        raise UnknownComponentError(
            f"Unknown topology feature(s) {unknown}. Available: {list(KNOWN_TOPOLOGY_FEATURES)}."
        )
    return features


def _undirected_degrees(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Incident-edge count assuming the project-wide undirected storage convention
    (every undirected edge appears once as (u,v) and once as (v,u))."""
    if edge_index.numel() == 0:
        return torch.zeros(num_nodes)
    return torch.bincount(edge_index[0], minlength=num_nodes).float()


def _clustering_coefficients(edge_index: torch.Tensor, num_nodes: int,
                             degrees: torch.Tensor) -> torch.Tensor:
    """Local clustering per node; O(sum(deg^2)) but only used when explicitly requested."""
    adj: dict[int, set[int]] = {i: set() for i in range(num_nodes)}
    if edge_index.numel():
        src, dst = edge_index[0].tolist(), edge_index[1].tolist()
        for u, v in zip(src, dst):
            adj[u].add(v)
    out = torch.zeros(num_nodes)
    for v in range(num_nodes):
        k = degrees[v]
        if k < 2:
            continue  # 0-division defined as 0
        neighbors = sorted(adj[v])
        links = 0
        for i, a in enumerate(neighbors):
            for b in neighbors[i + 1:]:
                if b in adj[a]:
                    links += 1
        out[v] = 2.0 * links / (k * (k - 1))
    return out


def extract_topology_features(
    edge_index: torch.Tensor,
    num_nodes: int,
    features=DEFAULT_TOPOLOGY_FEATURES,
) -> torch.Tensor:
    """Compute aligned topology features for every node (see module docstring)."""
    feature_names = resolve_topology_features(features)
    if num_nodes < 1:
        raise ValueError(f"num_nodes must be >= 1, got {num_nodes}")
    if edge_index.dim() != 2 or (edge_index.numel() and edge_index.shape[0] != 2):
        raise ValueError(f"edge_index must be [2, E], got {tuple(edge_index.shape)}")

    columns: list[torch.Tensor] = []
    degrees: torch.Tensor | None = None
    for name in feature_names:
        if name in ("degree", "normalized_degree") and degrees is None:
            degrees = _undirected_degrees(edge_index, num_nodes)
        if name == "degree":
            columns.append(degrees)
        elif name == "normalized_degree":
            columns.append(degrees / max(float(degrees.max()), 1.0))
        elif name == "clustering":
            if degrees is None:
                degrees = _undirected_degrees(edge_index, num_nodes)
            columns.append(_clustering_coefficients(edge_index, num_nodes, degrees))
        else:  # defensive: resolve_topology_features should have caught this
            raise UnknownComponentError(f"Unhandled topology feature {name!r}")
    return torch.stack(columns, dim=1).float()


def describe_topology_statistics(edge_index: torch.Tensor, num_nodes: int,
                                 features=DEFAULT_TOPOLOGY_FEATURES) -> dict:
    """Live-read statistics of extracted features (never hardcoded anywhere)."""
    t = extract_topology_features(edge_index, num_nodes, features)
    stats: dict = {"num_nodes": int(num_nodes),
                   "features": list(resolve_topology_features(features))}
    degrees = t[:, list(resolve_topology_features(features)).index("degree")] \
        if "degree" in resolve_topology_features(features) else \
        _undirected_degrees(edge_index, num_nodes)
    stats["degree"] = {
        "min": int(degrees.min()), "max": int(degrees.max()),
        "mean": round(float(degrees.mean()), 4), "std": round(float(degrees.std()), 4),
    }
    names = resolve_topology_features(features)
    stats["feature_range"] = {
        name: [round(float(t[:, j].min()), 6), round(float(t[:, j].max()), 6)]
        for j, name in enumerate(names)
    }
    return stats
