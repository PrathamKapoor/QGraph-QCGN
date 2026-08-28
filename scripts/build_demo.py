"""Build the hackathon demo: collect REAL artifacts into demo/data.js + PNG charts.

Everything the demo shows is generated from actual experiment artifacts:
  - stage baseline results (experiments/*/summary.json)
  - Stage-3 matrix aggregate (data/processed/analysis/stage3_aggregate.json)
  - Stage-4 multiscale aggregate + recommendation
  - PCA embeddings (data/processed/analysis/pca_*.json)
  - per-node quantum trace (conditioning_trace / per_node_trace)
No fabricated numbers anywhere; missing artifacts are omitted, not invented.
"""
from __future__ import annotations

import json
import glob
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"
ASSETS = DEMO / "assets"
ANALYSIS = ROOT / "data" / "processed" / "analysis"


def load_json(path: Path):
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def collect_stage_baselines() -> dict:
    """Frozen headline results, read from actual summary.json files."""
    out = {}

    def first_run(pattern, exclude=()):
        runs = sorted(glob.glob(str(ROOT / "experiments" / pattern / "summary.json")))
        runs += sorted(glob.glob(str(ROOT / "experiments" / "**" / pattern / "summary.json")))
        runs = [r for r in runs
                if not any(x in r for x in exclude)]
        return json.loads(open(runs[-1]).read()) if runs else None

    not_stage4 = ("multiscale", "manual_", "budgetmatch")
    gcn = first_run("2026-*_gcn_cora")
    qgcn = first_run("*_qgcn_cora", exclude=not_stage4 + ("topology", "adaptive"))
    gcn_m = first_run("2026-*_gcn_mutag")
    qgcn_m = first_run("*_qgcn_mutag", exclude=not_stage4 + ("topology", "adaptive"))
    zx_m = first_run("*mutag_qgcn_zx_base*")
    ms_m = first_run("*mutag_ms_full*")
    zx = first_run("*qgcn_h16_budgetmatch*")
    ms = None
    ms_runs = [r for r in sorted(glob.glob(str(ROOT / "experiments" / "multiscale" / "*ms_full_s42*" / "summary.json")))
               if "mutag" not in r]
    if ms_runs:
        ms = json.loads(open(ms_runs[-1]).read())
    ctrl = None
    ctrl_runs = [r for r in sorted(glob.glob(str(ROOT / "experiments" / "multiscale" /
                                            "*pmatched_true*" / "summary.json")))
                 if "mutag" not in r]
    if ctrl_runs:
        ctrl = json.loads(open(ctrl_runs[-1]).read())

    if gcn:
        out["gcn_cora"] = {"acc": gcn["test_metrics"]["accuracy"],
                           "f1": gcn["test_metrics"]["f1_macro"]}
    if qgcn:
        out["qgcn_cora_zall"] = {"acc": qgcn["test_metrics"]["accuracy"],
                                 "f1": qgcn["test_metrics"]["f1_macro"]}
    if zx:
        out["qgcn_cora_zx"] = {"acc": zx["test_metrics"]["accuracy"],
                               "f1": zx["test_metrics"]["f1_macro"]}
    if gcn_m:
        out["gcn_mutag"] = {"acc": gcn_m["test_metrics"]["accuracy"],
                            "f1": gcn_m["test_metrics"]["f1_macro"]}
    if qgcn_m:
        out["qgcn_mutag_zall"] = {"acc": qgcn_m["test_metrics"]["accuracy"],
                                  "f1": qgcn_m["test_metrics"]["f1_macro"]}
    if zx_m:
        out["qgcn_mutag_zx"] = {"acc": zx_m["test_metrics"]["accuracy"],
                                "f1": zx_m["test_metrics"]["f1_macro"]}
    if ms_m:
        out["ms_full_mutag"] = {"acc": ms_m["test_metrics"]["accuracy"],
                                "f1": ms_m["test_metrics"]["f1_macro"]}
    if ms:
        out["ms_full_cora"] = {"acc": ms["test_metrics"]["accuracy"],
                               "f1": ms["test_metrics"]["f1_macro"]}
    if ctrl:
        out["pmatched_control_cora"] = {"acc": ctrl["test_metrics"]["accuracy"],
                                        "f1": ctrl["test_metrics"]["f1_macro"]}
    return out


def collect_stage3_matrix() -> list:
    agg = load_json(ANALYSIS / "stage3_aggregate.json") or []
    rows = []
    for a in agg:
        if a["config"].startswith(("angle/", "reuploading/")):
            rows.append({
                "config": a["config"],
                "kind": a["kind"],
                "val": a.get("mean_val_acc"),
                "acc": a["acc_mean"], "acc_std": a.get("acc_std"),
                "f1": a["f1_mean"],
                "runtime_s": a["runtime_mean_s"],
            })
    rows.sort(key=lambda r: -(r["val"] or 0))
    return rows


def collect_stage4() -> dict:
    agg = load_json(ANALYSIS / "stage4_aggregate.json") or []
    rec = load_json(ANALYSIS / "stage4_recommendation.json")
    return {"variants": agg, "recommendation": rec}


def collect_pca() -> dict:
    out = {}
    for name in ("gcn_cora", "qgcn_cora", "topology_qgcn_cora",
                 "adaptive_topology_qgcn_cora"):
        p = load_json(ANALYSIS / f"pca_{name}.json")
        if p:
            out[name] = p
    return out


def collect_quantum_explanation() -> dict:
    """A real per-node trace from the Stage-2 adaptive model (interpretability demo)."""
    tr = load_json(ANALYSIS / "conditioning_trace_adaptive_topology_qgcn_cora.json")
    if not tr:
        return None
    n0 = 0
    return {
        "description": ("Real trace: one Cora node through the hybrid pipeline. "
                        "Topology features modulate the quantum circuit; measurements "
                        "become the classical features used for prediction."),
        "node_id": tr["nodes"][n0],
        "label": tr.get("predicted_classes", [None])[0],
        "topology_features": tr["topology_features"][n0],
        "base_parameters": tr["base_parameters"],
        "conditioning_delta": tr["conditioning_delta"][n0],
        "quantum_output": None,  # not stored in this artifact; keep honest
        "effective_parameters_first4": tr.get("effective_parameters_first4", [[None]])[0],
    }


def make_charts(baselines: dict) -> list:
    """Generate PNG charts from real data (matplotlib, offline)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ASSETS.mkdir(parents=True, exist_ok=True)
    made = []

    # 1) Cora results comparison
    labels, vals = [], []
    order = [("gcn_cora", "Classical GCN"),
             ("qgcn_cora_zx", "QGCN (ZX, Stage-3 backend)"),
             ("qgcn_cora_zall", "QGCN (Z-only, Stage-1)"),
             ("ms_full_cora", "MultiScaleQGCN full"),
             ("pmatched_control_cora", "Param-matched control")]
    for key, label in order:
        if key in baselines:
            labels.append(label)
            vals.append(baselines[key]["acc"])
    if labels:
        fig, ax = plt.subplots(figsize=(8, 4.2))
        # quantum-containing models green, classical/control blue
        def is_quantum(label: str) -> bool:
            return label.startswith(("QGCN", "MultiScale"))
        colors = ["#41ab5d" if is_quantum(l) else "#2c7fb8" for l in labels]
        bars = ax.barh(labels[::-1], vals[::-1], color=colors[::-1])
        ax.set_xlabel("Cora test accuracy")
        ax.set_title("Cora node-classification accuracy (all values from real runs)")
        ax.set_xlim(0, 1.0)
        for b, v in zip(bars, vals[::-1]):
            ax.text(v + 0.01, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=9)
        ax.axvline(1 / 7, color="#999999", linestyle=":", linewidth=1)
        ax.annotate("chance (1/7)", xy=(1 / 7 + 0.01, len(labels) - 0.55),
                    fontsize=8, color="#666666")
        from matplotlib.patches import Patch

        ax.legend(handles=[Patch(color="#2c7fb8", label="classical / control"),
                           Patch(color="#41ab5d", label="quantum-containing model")],
                  loc="lower right", fontsize=8)
        fig.tight_layout()
        p = ASSETS / "chart_cora_results.png"
        fig.savefig(p, dpi=140)
        plt.close(fig)
        made.append(p.name)

    # 2) PCA scatter of quantum embeddings (real extracted embeddings)
    pca = collect_pca()
    if pca:
        fig, axes = plt.subplots(1, len(pca), figsize=(4 * len(pca), 3.8),
                                 sharey=True)
        if len(pca) == 1:
            axes = [axes]
        for ax, (name, art) in zip(axes, pca.items()):
            pts = np.array(art["points_2d"])
            labs = np.array(art["labels"])
            for c in sorted(set(labs.tolist())):
                m = labs == c
                ax.scatter(pts[m, 0], pts[m, 1], s=6, alpha=0.6, label=f"class {c}")
            evr = art["explained_variance_ratio_top2"]
            short = (name.replace("_cora", "").replace("adaptive_", "adaptive\n")
                     .replace("topology_qgcn", "topology\nQGCN")
                     .replace("qgcn", "QGCN").replace("gcn", "GCN"))
            ax.set_title(f"{short}\n(top-2 var: {evr[0]:.2f}, {evr[1]:.2f})", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
        axes[0].set_ylabel("PC2")
        for ax in axes:
            ax.set_xlabel("PC1")
        handles, _ = axes[0].get_legend_handles_labels()
        fig.legend(handles, sorted(set(pca["gcn_cora"]["labels"])),
                   loc="lower center", ncol=min(7, len(set(pca["gcn_cora"]["labels"]))),
                   fontsize=8)
        fig.suptitle("PCA of learned embeddings, Cora test split (identical procedure per model)",
                     fontsize=10)
        fig.tight_layout(rect=(0, 0.08, 1, 0.95))
        p = ASSETS / "chart_pca_embeddings.png"
        fig.savefig(p, dpi=140)
        plt.close(fig)
        made.append(p.name)

    return made


def collect_all(**overrides) -> dict:
    """Single entry point: assemble the full demo data dict from real artifacts.

    Keyword overrides (e.g. ``notebook_live={...}``) are merged verbatim so the
    reproducibility notebook can publish values it measured live (possibly with
    modified weights) directly into the demo page.
    """
    baselines = collect_stage_baselines()
    stage3 = collect_stage3_matrix()
    stage4 = collect_stage4()
    pca = collect_pca()
    quantum_demo = collect_quantum_explanation()
    charts = make_charts(baselines)

    # environment provenance (real versions)
    import platform
    import torch, qiskit
    import torch_geometric
    env = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_geometric": torch_geometric.__version__,
        "qiskit": qiskit.__version__,
        "cpu_only": not torch.cuda.is_available(),
    }

    data = {
        "baselines": baselines,
        "stage3_matrix": stage3,
        "stage4": stage4,
        "pca": pca,
        "quantum_explanation": quantum_demo,
        "charts": charts,
        "environment": env,
        "generated_note": ("All numbers on this page were read from executed experiment "
                           "artifacts in this repository (experiments/, "
                           "data/processed/analysis/). Nothing is hardcoded."),
    }
    data.update(overrides)
    return data


def write_data_js(data: dict) -> Path:
    (DEMO / "data.js").write_text(
        "// AUTO-GENERATED — do not edit by hand.\n"
        "// Regenerate: PYTHONPATH=. python scripts/build_demo.py\n"
        "// or run the final 'Publish to demo' cell of notebooks/reproducible_results.ipynb\n"
        + "window.QGRAPH_DATA = " + json.dumps(data, indent=1) + ";\n",
        encoding="utf-8")
    return DEMO / "data.js"


def main():
    DEMO.mkdir(parents=True, exist_ok=True)
    data = collect_all()
    path = write_data_js(data)
    print(f"{path} written ({len(data.get('charts', []))} charts: {data.get('charts')})")


if __name__ == "__main__":
    main()
