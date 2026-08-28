"""Generate topology statistics artifacts (Stage 2 Phase D).

Reads actual dataset tensors; writes data/processed/topology_statistics_<name>.json.
Values are never hardcoded anywhere — this script is their single source.
"""

from __future__ import annotations

import json
from pathlib import Path

from qgraph.data.loaders import load_dataset
from qgraph.data.topology import describe_topology_statistics
from qgraph.data.validation import validate_graph_dataset, validate_node_data


def main() -> None:
    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = [
        ("cora", "node_classification"),
        ("mutag", "graph_classification"),
        ("topology_controlled_node", "node_classification"),
    ]
    for name, task in targets:
        bundle = load_dataset({"name": name, "task": None, "root": "data/raw",
                               "split_seed": 42})
        if task == "node_classification":
            validate_node_data(bundle.data, n_classes=bundle.num_classes)
            stats = describe_topology_statistics(bundle.data.edge_index,
                                                 int(bundle.data.x.shape[0]))
        else:
            validate_graph_dataset(bundle.data, n_classes=bundle.num_classes)
            per_graph = [
                describe_topology_statistics(g.edge_index, int(g.x.shape[0]))
                for g in bundle.data
            ]
            degs = [d["degree"] for d in per_graph]
            stats = {
                "num_graphs": len(bundle.data),
                "per_graph_degree_min": min(d["min"] for d in degs),
                "per_graph_degree_max": max(d["max"] for d in degs),
                "mean_of_mean_degree": round(
                    sum(d["mean"] for d in degs) / len(degs), 4),
                "features": per_graph[0]["features"],
            }
        payload = {
            "dataset": name,
            "source": bundle.source,
            "split_method": bundle.split_method,
            "statistics": stats,
        }
        path = out_dir / f"topology_statistics_{name}.json"
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        print(f"wrote {path}")
        print(json.dumps(stats)[:240], "\n")


if __name__ == "__main__":
    main()
