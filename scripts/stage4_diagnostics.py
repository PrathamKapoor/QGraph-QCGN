"""Stage 4 diagnostics + per-node trace collection on the completed runs.

For every experiment in experiments/multiscale/ with a checkpoint, compute:
  - per-configuration collapse diagnostics (effective rank, separation ratio,
    gradient statistics on one real training step, information funnel);
  - per-node trace artifact for the FIRST few nodes of each model.
Results go to data/processed/analysis/stage4/.
"""
from __future__ import annotations

import json
import os
import glob
from pathlib import Path

import numpy as np
import torch

from qgraph.evaluation.diagnostics import (
    collapse_diagnostics,
    extract_quantum_embeddings,
    gradient_diagnostics,
)
from qgraph.training.engine_utils import load_checkpoint_payload, rebuild_model_from_checkpoint
from qgraph.data.loaders import load_dataset


OUT_DIR = Path("data/processed/analysis/stage4")
RUNS = Path("experiments/multiscale")


def diag_for(run_dir: Path) -> dict:
    payload = load_checkpoint_payload(run_dir / "checkpoint.pt")
    model = rebuild_model_from_checkpoint(payload)
    bundle_name = "cora" if "cora" in run_dir.name else "mutag"
    bundle = load_dataset({"name": bundle_name, "task": None, "root": "data/raw"})
    # embeddings: handle the family of model forward signatures gracefully
    try:
        emb_payload = extract_quantum_embeddings(model, bundle, include_topology=False)
        emb = np.array(emb_payload["embeddings"])
        col = collapse_diagnostics(emb, emb_payload["labels"])
    except Exception as exc:
        col = {"error": f"embedding extraction failed: {exc}"}
        emb = None
    # gradient stats — one real step
    try:
        model.train()
        def step():
            if bundle_name == "cora":
                loss = torch.nn.functional.cross_entropy(
                    model(bundle.data, mask=bundle.data.train_mask),
                    bundle.data.y[bundle.data.train_mask])
            else:
                # graph task: take a single batch from the dataset
                from torch_geometric.loader import DataLoader
                from qgraph.data.synthetic import make_synthetic_graph_list
                # use whatever split the bundle has; if no split_indices, synth a small one
                from qgraph.data.loaders import load_dataset as _ld
                b = _ld({"name": "mutag", "task": None, "root": "data/raw",
                          "split_seed": 42})
                if hasattr(b, "split_indices"):
                    sub = [b.data[i] for i in b.split_indices.get("train",
                                                                 list(range(len(b.data))))[:8]]
                else:
                    sub = b.data[:8]
                loader = DataLoader(sub, batch_size=8, shuffle=False)
                batch = next(iter(loader))
                loss = torch.nn.functional.cross_entropy(model(batch), batch.y)
            loss.backward()
        gd = gradient_diagnostics(model, step)
    except Exception as exc:
        gd = {"error": f"gradient diagnostics failed: {exc}"}
    # per-node trace (only for node-classification multiscale models with the API)
    trace = None
    if hasattr(model, "per_node_trace"):
        try:
            trace = model.per_node_trace(bundle.data)
            # truncate to first 5 nodes for compactness
            for k in ("scales", "projected", "fused", "quantum_input", "quantum_output", "logits"):
                if isinstance(trace.get(k), list) and trace[k] and isinstance(trace[k][0], list):
                    trace[k] = trace[k][:5]
            if "hg_per_node" in trace:
                trace["hg_per_node"] = trace["hg_per_node"][:5]
        except Exception as exc:
            trace = {"error": str(exc)}
    return {"collapse": col, "gradients": gd, "per_node_trace": trace}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for run in sorted(RUNS.glob("*")):
        if not (run / "summary.json").exists():
            continue
        target = OUT_DIR / f"{run.name}.json"
        if target.exists():
            continue  # idempotent: skip if already done
        try:
            d = diag_for(run)
        except Exception as exc:
            d = {"error": str(exc)}
        target.write_text(json.dumps(d, default=str), encoding="utf-8")
        n_runs = len(list(RUNS.glob('*')))
        done = sum(1 for f in OUT_DIR.glob("*.json"))
        print(f"  [{done}/{n_runs}] {run.name} -> {target.name}")


if __name__ == "__main__":
    main()
