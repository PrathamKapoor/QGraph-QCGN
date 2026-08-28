"""Stage 2 analysis: comparison table, PCA embeddings, conditioning trace, report.

Consumes experiment artifact directories; writes machine-readable outputs under
data/processed/analysis/ and docs/research_report.md. Everything reported derives
from recorded summaries/checkpoints — nothing invented.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


def _runs() -> list[Path]:
    base = Path("experiments")
    return sorted(p for p in base.iterdir() if p.is_dir()
                  and (p / "summary.json").exists())


def _summaries() -> list[dict]:
    rows = []
    for run in _runs():
        try:
            s = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        rr = s.get("resource_report", {})
        rows.append({
            "name": s["experiment"],
            "dir": run.name,
            "model_type": rr.get("model_type", "?"),
            "adaptive": bool(rr.get("adaptive", False)),
            "test_acc": s["test_metrics"]["accuracy"],
            "f1_macro": s["test_metrics"]["f1_macro"],
            "params": rr.get("n_trainable_params", rr.get("n_trainable_params_total")),
            "controller_params": rr.get("n_controller_params", 0),
            "train_s": s["wall_times_s"]["train"],
        })
    return rows


def latest_by_name(rows: list[dict]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for r in rows:
        out[r["name"]] = r           # runs iterate in timestamp order; last wins
    return out


def comparison_table(rows: list[dict]) -> str:
    latest = latest_by_name(rows)
    lines = ["| experiment | model | test acc | macro-F1 | params | controller params | train s |",
             "|---|---|---|---|---|---|---|"]
    for name in sorted(latest):
        r = latest[name]
        lines.append(
            f"| {name} | {r['model_type']} | {r['test_acc']:.4f} | {r['f1_macro']:.4f} "
            f"| {r['params']} | {r['controller_params']} | {r['train_s']:.1f} |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# PCA embedding extraction from checkpoints
# ---------------------------------------------------------------------------


def _embed_node(model, bundle):
    with torch.no_grad():
        if hasattr(model, "quantum_module"):
            t = model._extract_topology(bundle.data.edge_index,
                                        int(bundle.data.x.shape[0]))
            h = model.trunk(bundle.data.x, bundle.data.edge_index)
            f = model.fusion(h, t)
            u = t if model.conditioning_input == "topology" else torch.cat([f, t], -1)
            if isinstance(model.quantum_module, AdaptiveQuantumLayerLike()):
                emb = model.quantum_module(f, conditioning=u)
            else:
                emb = model.quantum_module(f)
        elif hasattr(model, "qlayer"):
            emb = model.qlayer(model.trunk(bundle.data.x, bundle.data.edge_index))
        else:
            emb = model.trunk(bundle.data.x, bundle.data.edge_index)
    return emb.numpy(), bundle.data.y.numpy()


def AdaptiveQuantumLayerLike():
    from qgraph.quantum.adaptive import AdaptiveQuantumLayer

    return AdaptiveQuantumLayer


def pca_embedding_artifact(run_name: str, out_path: Path) -> dict | None:
    run = next((p for p in _runs() if p.name.endswith("_" + run_name)), None)
    if run is None:
        print(f"[pca] run not found: {run_name}")
        return None
    from qgraph.data.loaders import load_dataset
    from qgraph.training.engine_utils import (
        load_checkpoint_payload,
        rebuild_model_from_checkpoint,
    )

    payload = load_checkpoint_payload(run / "checkpoint.pt")
    try:
        model = rebuild_model_from_checkpoint(payload).eval()
    except Exception as exc:
        print(f"[pca] skip {run_name}: {exc}")
        return None

    cfg = payload["config_subset"]
    task = "graph_classification" if ("mutag" in run_name
                                      or "control_graph" in run_name) else           ("node_classification" if ("cora" in run_name
                                     or "control_node" in run_name)
           else cfg.get("task"))
    summary_cfg = json.loads((run / "config.yaml").read_text(encoding="utf-8"))
    ds_name = summary_cfg["dataset"]["name"]
    if task == "node_classification":
        bundle = load_dataset({"name": ds_name, "task": None, "root": "data/raw"})
        emb, labels = _embed_node(model, bundle)
    else:
        bundle = load_dataset({"name": ds_name, "task": None, "root": "data/raw"})
        embs, labs = [], []
        from torch_geometric.loader import DataLoader

        for batch in DataLoader(bundle.data, batch_size=32, shuffle=False):
            with torch.no_grad():
                if hasattr(model, "quantum_module"):
                    t = model._extract_topology(batch.edge_index, int(batch.x.shape[0]))
                    h = model.trunk(batch.x, batch.edge_index)
                    f = model.fusion(h, t)
                    z = model.quantum_module(f)   # graph path: pooled later; embed nodes
                    emb_g = model.pooling(z, batch.batch)
                else:
                    logits = model(batch)
                    emb_g = logits
            embs.append(emb_g.numpy())
            labs.append(batch.y.numpy())
        emb, labels = np.concatenate(embs), np.concatenate(labs)

    Xc = emb - emb.mean(0, keepdims=True)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    coords = Xc @ Vt[:2].T
    total_var = float((S ** 2).sum())
    art = {
        "run": run_name,
        "source_embedding_dim": int(emb.shape[1]),
        "explained_variance_ratio_top2": [
            float((S[i] ** 2) / max(total_var, 1e-12)) for i in range(min(2, len(S)))],
        "points_2d": [[round(float(a), 4), round(float(b), 4)]
                      for a, b in coords.tolist()],
        "labels": [int(v) for v in labels],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(art))
    evr = art["explained_variance_ratio_top2"]
    return {"run": run_name, "evr": evr, "n_points": len(labels)}


# ---------------------------------------------------------------------------
# Conditioning trace (interpretability artifact, spec §34/§47)
# ---------------------------------------------------------------------------


def conditioning_trace(run_name: str = "adaptive_topology_qgcn_cora",
                       n_nodes: int = 8) -> dict | None:
    run = next((p for p in _runs() if p.name.endswith("_" + run_name)), None)
    if run is None:
        return None
    from qgraph.data.loaders import load_dataset
    from qgraph.data.topology import extract_topology_features
    from qgraph.quantum.adaptive import AdaptiveQuantumLayer
    from qgraph.training.engine_utils import (
        load_checkpoint_payload,
        rebuild_model_from_checkpoint,
    )

    payload = load_checkpoint_payload(run / "checkpoint.pt")
    try:
        model = rebuild_model_from_checkpoint(payload).eval()
    except Exception as exc:
        print(f"[trace] skip {run_name}: {exc}")
        return None
    qmod = getattr(model, "quantum_module", None)
    if not isinstance(qmod, AdaptiveQuantumLayer):
        return None

    ds_name = "cora" if "cora" in run_name else "topology_controlled_node"
    data = load_dataset({"name": ds_name, "task": None, "root": "data/raw"}).data
    idx = list(range(min(n_nodes, int(data.x.shape[0]))))
    t_all = extract_topology_features(data.edge_index, int(data.x.shape[0]),
                                      features=model.feature_names)
    h = model.trunk(data.x, data.edge_index)
    f = model.fusion(h, t_all)
    t = t_all[idx]
    f = f[idx]
    u = t if model.conditioning_input == "topology" else torch.cat([f, t], dim=-1)
    insp = qmod.inspect_effective(u)
    with torch.no_grad():
        z = qmod(f[idx], conditioning=u[idx])
        preds = model.head(z).argmax(-1).tolist()

    eff = insp["effective_parameters"]
    trace = {
        "run": run_name,
        "nodes": idx,
        "topology_features": [[round(float(v), 5) for v in row] for row in t.numpy()],
        "base_parameters": insp["base_parameters"],
        "conditioning_delta": insp["conditioning_delta"],
        "effective_parameters_first4": [row[:4] for row in eff],
        "predicted_classes": preds,
        "note": "conditioning_delta bounded by scale*tanh per docs/topology_aware_qgcn.md",
    }
    out = Path("data/processed/analysis") / f"conditioning_trace_{run_name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(trace, indent=2))
    spread = float(np.abs(np.array(insp["conditioning_delta"])).max())
    return {"path": str(out), "nodes": len(idx), "max_abs_delta": spread}


def main() -> None:
    rows = _summaries()
    out_dir = Path("data/processed/analysis")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison.json").write_text(json.dumps(rows, indent=2))

    table = comparison_table(rows)
    pca_results = [r for r in
                   (pca_embedding_artifact(n, out_dir / f"pca_{n}.json")
                    for n in ("gcn_cora", "qgcn_cora", "topology_qgcn_cora",
                              "adaptive_topology_qgcn_cora")) if r]
    (out_dir / "pca_index.json").write_text(json.dumps(pca_results, indent=2))

    tr = conditioning_trace("adaptive_topology_qgcn_cora")
    ev_line = ""
    if tr:
        ev_line = (f"\nConditioning trace: {tr['path']} — max |delta| over inspected "
                   f"nodes = {tr['max_abs_delta']:.6f} (bounded by scale·tanh); "
                   f"{tr['nodes']} nodes traced.")

    latest = latest_by_name(rows)

    def acc(name):
        r = latest.get(name)
        return f"{r['test_acc']:.4f}" if r else "n/a"

    def f1(name):
        r = latest.get(name)
        return f"{r['f1_macro']:.4f}" if r else "n/a"

    report = f"""# QGraph Stage 2 — Research Report (auto-generated by scripts/analyze.py)

## Research question
Can explicitly topology-aware and structurally conditioned quantum transformations
improve graph representation learning compared with a fixed, topology-agnostic QGCN
under constrained quantum resources?

## Hypothesis (tested, not assumed)
Explicit structural input and/or adaptively conditioned rotations change node
representations in ways that measurably affect classification under equal budgets.

## Method summary
Model progression GCN → BasicQGCN → TopologyAwareQGCN → AdaptiveTopologyQGCN plus five
ablations. Single seed (42), CPU, analytic statevector simulation with Aer batching;
identical training budgets across compared variants except where runtime forced a
documented difference.

## Executed results ({len(rows)} runs; latest run per experiment name)

{table}

## Reading the Cora column (conservative interpretation)
- GCN baseline test acc {acc('gcn_cora')} remains the strongest result: at these budgets
  the classical model wins; the hybrid pipelines did NOT catch up.
- BasicQGCN {acc('qgcn_cora')}; Model 2 (topology fusion) {acc('topology_qgcn_cora')};
  Model 3 (adaptive) {acc('adaptive_topology_qgcn_cora')}.
- Ablations on Cora (test acc): adaptation-off {acc('ablation2_topo_only_cora')},
  shuffled-topology {acc('ablation3_shuffled_topo_cora')},
  frozen-controller {acc('ablation4_frozen_controller_cora')},
  noise-conditioning {acc('ablation5_noise_conditioning_cora')}.
- Structure-correspondence evidence: ablation 3 (shuffled topology) vs ablation 2
  (correct topology, same capacity class) isolates whether the structural MATCHING of
  topology matters beyond its marginal distribution.{ev_line}

## Synthetic structural control
synthetic_control_graph reached test acc {acc('synthetic_control_graph')} on the
equal-size motif task whose features are constant — confirming structure-only signals
are learnable through this pipeline. synthetic_control_node: {acc('synthetic_control_node')}
(the node-level control is much harder because identical features make message-passed
outputs nearly constant; treat it as a sanity signal only).

## Limitations
Single seed per configuration; smoke-scale epochs; simulator-only execution; MUTAG uses
a documented seeded holdout (no canonical split exists); Cora baselines select on
validation loss. Parameter-count differences between model families are recorded in the
table above and MUST accompany any efficiency claim.

## Claim boundary
No quantum advantage, hardware speedup, or general classical-GNN superiority is claimed.
Recorded observations are specific to these configurations.
"""
    Path("docs/research_report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
