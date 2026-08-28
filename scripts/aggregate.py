"""Stage 3 aggregation: multi-seed stats, paired comparison, study report (Phases Q/R/X/Y).

Reads every summary under experiments/ (Stage-3 runs live in experiments/matrix/,
named m3_<encoding>_<ansatz>_<entanglement>_d<depth>_q<qubits>_<measurement>[_projN]_s<seed>),
aggregates per configuration, performs same-seed-set paired comparisons between
configurations, and generates reports/quantum_representation_study.md.

Selection for any 'representative'/'recommended' label uses VALIDATION metrics only.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

RUNS_DIR = Path("experiments")
MATRIX_DIR = RUNS_DIR / "matrix"
OUT_DIR = Path("data/processed/analysis")
REPORT = Path("reports/quantum_representation_study.md")

M3_RE = re.compile(
    r"m3_(?P<encoding>angle|reuploading)_(?P<ansatz>ry|ryrz)_(?P<entanglement>linear|ring)"
    r"_d(?P<depth>\d)_q(?P<n_qubits>\d+)_(?P<measurement>z_all|zx|xyz)"
    r"(?:_proj(?P<proj>\d+))?")


def load_runs() -> list[dict]:
    rows = []
    candidates = sorted(RUNS_DIR.glob("*")) + sorted(MATRIX_DIR.glob("*"))
    for d in candidates:
        sf = d / "summary.json"
        if not sf.is_file():
            continue
        try:
            s = json.loads(sf.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        m_seed = re.search(r"_s(\d+)$", d.name)
        row = {
            "dir": d.name,
            "name": s["experiment"],
            "seed": int(m_seed.group(1)) if m_seed else s.get("seed"),
            "dataset": "cora" if "cora" in s["experiment"] else
                       ("mutag" if "mutag" in s["experiment"] else
                        ("synthetic" if "synthetic" in s["experiment"] else "?")),
            "test_acc": s["test_metrics"]["accuracy"],
            "f1_macro": s["test_metrics"]["f1_macro"],
            "best_val_acc": _best_val_accuracy(d),
            "train_s": s["wall_times_s"]["train"],
            "params": s.get("resource_report", {}).get(
                "n_trainable_params", s.get("resource_report", {})
                .get("n_trainable_params_total")),
            "model_type": s.get("resource_report", {}).get("model_type", "?"),
            "config": s.get("config", {}),
        }
        m = M3_RE.match(s["experiment"])
        if m:
            row.update({k: v for k, v in m.groupdict().items()})
            row["axis_config"] = (
                f"{m['encoding']}/{m['ansatz']}+{m['entanglement']}"
                f"/d{m['depth']}/q{m['n_qubits']}/{m['measurement']}"
                + (f"/proj{m['proj']}" if m.group("proj") else ""))
        else:
            row["axis_config"] = None
        rows.append(row)
    return rows


def _best_val_accuracy(run_dir: Path) -> float | None:
    hist = run_dir / "history.csv"
    if not hist.is_file():
        return None
    import csv as _csv

    best, best_col = None, None
    with open(hist, newline="", encoding="utf-8") as fh:
        reader = _csv.DictReader(fh)
        cols = [c for c in reader.fieldnames or [] if c.endswith(".accuracy")]
        val_cols = [c for c in cols if c.startswith("val")]
        if not val_cols:
            return None
        col = val_cols[0]
        for r in reader:
            try:
                v = float(r[col])
            except (TypeError, ValueError):
                continue
            if best is None or v > best:
                best, best_col = v, col
    return best


def aggregate(rows: list[dict]) -> list[dict]:
    """Per axis-config multi-seed aggregates; single-seed entries are flagged."""
    groups: dict[str, list[dict]] = {}
    for r in rows:
        key = r.get("axis_config") or f"baseline:{r['name']}"
        groups.setdefault(key, []).append(r)
    out = []
    for key, rs in sorted(groups.items()):
        accs = np.array([r["test_acc"] for r in rs], dtype=float)
        f1s = np.array([r["f1_macro"] for r in rs], dtype=float)
        trs = np.array([r["train_s"] for r in rs], dtype=float)
        vals = [r["best_val_acc"] for r in rs]
        out.append({
            "config": key,
            "n_seeds": len(rs),
            "seeds": sorted(int(r["seed"]) if r["seed"] is not None else -1 for r in rs),
            "kind": "multi-seed" if len(rs) > 1 else "single-run",
            "mean_val_acc": round(float(np.nanmean(vals)), 4) if vals else None,
            "acc_mean": round(float(accs.mean()), 4),
            "acc_std": round(float(accs.std(ddof=1)), 4) if len(accs) > 1 else None,
            "f1_mean": round(float(f1s.mean()), 4),
            "f1_std": round(float(f1s.std(ddof=1)), 4) if len(f1s) > 1 else None,
            "runtime_mean_s": round(float(trs.mean()), 1),
            "runtime_std_s": round(float(trs.std(ddof=1)), 1) if len(trs) > 1 else None,
            "params": rs[0]["params"],
            "dataset": rs[0]["dataset"],
            "_members": rs,
        })
    return out


def paired_comparison(agg: list[dict], cfg_a: str, cfg_b: str) -> dict | None:
    """Same-seed-set paired difference A-B from per-run values."""
    ra = next((a for a in agg if a["config"] == cfg_a), None)
    rb = next((a for a in agg if a["config"] == cfg_b), None)
    if not ra or not rb:
        return None
    sa = {int(m["seed"]): m["test_acc"] for m in ra["_members"]}
    sb = {int(m["seed"]): m["test_acc"] for m in rb["_members"]}
    common = sorted(set(sa) & set(sb))
    if len(common) < 2:
        return {"cfg_a": cfg_a, "cfg_b": cfg_b,
                "note": "fewer than 2 shared seeds; no paired statistic reported"}
    diffs = np.array([sa[s] - sb[s] for s in common], dtype=float)
    return {"cfg_a": cfg_a, "cfg_b": cfg_b, "seeds": common,
            "mean_diff": round(float(diffs.mean()), 4),
            "std_diff": round(float(diffs.std(ddof=1)), 4),
            "per_seed_diffs": {str(s): round(float(d), 4) for s, d in zip(common, diffs)},
            "significance_note": "no significance test performed at n<=3 seeds; "
                                 "means/stds are descriptive only."}


def select_representative(tier1_rows: list[dict]) -> tuple[str | None, str]:
    """Pre-registered rule: highest MEAN VALIDATION accuracy among tier-1 configs;
    ties -> lower mean runtime -> fewer params. Validation-only selection."""
    agg = {a["config"]: a for a in tier1_rows}
    cand = [a for k, a in agg.items() if k.startswith(("angle/", "reuploading/"))
            and "/d2/" in k and "/q4/" in k and a["mean_val_acc"] is not None]
    if not cand:
        return None, "no tier-1 candidates found"
    cand.sort(key=lambda a: (-a["mean_val_acc"], a["runtime_mean_s"], a["params"]))
    winner = cand[0]
    why = (f"highest mean validation accuracy {winner['mean_val_acc']} "
           f"(ties broken by runtime then params, pre-registered rule)")
    return winner["config"], why


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    rows = load_runs()
    agg = aggregate(rows)
    (OUT_DIR / "stage3_aggregate.json").write_text(json.dumps(agg, indent=2))

    tier1 = [a for a in agg if a["config"].startswith(("angle/", "reuploading/"))]
    rep_cfg, rep_why = select_representative(tier1)

    # paired comparisons: encoding effect on the ryrz/ring pair (if both exist)
    pairs = []
    keys = {a["config"] for a in agg}
    for enc in ("angle", "reuploading"):
        ka, kb = f"{enc}/ryrz+ring/d2/q4/z_all", f"{enc}/ry+ring/d2/q4/z_all"
        if ka in keys and kb in keys:
            pc = paired_comparison(agg, ka, kb)
            if pc:
                pairs.append(pc)

    lines = ["# Quantum Representation Study — Results Report",
             "",
             "Auto-generated by scripts/aggregate.py from recorded artifacts.",
             ""]
    lines += ["## Multi-seed aggregate (per configuration)", "",
              "| config | kind | seeds | mean val-acc | test acc mean±std | macro-F1 mean±std | runtime mean±std s | params |",
              "|---|---|---|---|---|---|---|---|"]
    for a in agg:
        std_a = f"± {a['acc_std']}" if a["acc_std"] is not None else "(single-run)"
        std_f = f"± {a['f1_std']}" if a["f1_std"] is not None else ""
        std_r = f"± {a['runtime_std_s']}" if a["runtime_std_s"] is not None else ""
        lines.append(
            f"| {a['config']} | {a['kind']} | {a['seeds']} | {a['mean_val_acc']} "
            f"| {a['acc_mean']} {std_a} | {a['f1_mean']} {std_f} "
            f"| {a['runtime_mean_s']} {std_r} | {a['params']} |")

    if rep_cfg:
        lines += ["", "## Representative Tier-1 configuration (selection: validation only)",
                  "", f"`{rep_cfg}` — {rep_why}."]
    if pairs:
        lines += ["", "## Paired comparisons (same seed set)", ""]
        for p in pairs:
            lines.append(f"- `{p['cfg_a']}` − `{p['cfg_b']}`: mean Δacc="
                         f"{p.get('mean_diff', 'n/a')} ± {p.get('std_diff', 'n/a')} "
                         f"over seeds {p.get('seeds', 'n/a')}. {p.get('significance_note','')}")
    lines += ["", "## Interpretation discipline",
              "",
              "Single-run rows are NOT aggregated results. No significance claims at this ",
              "seed count. Diagnostics describe representations rather than rank them."]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {REPORT} ({len(agg)} configs)")
    print("\n".join(lines[:24]))


if __name__ == "__main__":
    main()
