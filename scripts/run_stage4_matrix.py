"""Stage 4 experiment matrix: MultiScaleQGCN ablations on Cora and MUTAG (Phases S/T).

Frozen Stage-3 quantum backend (QBACKEND_V1): angle/ryrz/linear/d2/q4/zx.

Cora matrix (seeds 42, 43) — budget-matched ~15 min/run on this machine:
  classical gcn (baseline reference, budget-matched to 40 epochs)
  basic qgcn qbackend_v1 (no scales)
  ms_h0, ms_h0_h1, ms_h0_h1_h2, ms_h0_hg, ms_full (concat)
  ms_full_mean (fusion=mean)
  param-matched BasicQGCN (hidden_dim 32) with same qbackend_v1
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from qgraph.quantum.backends import QBACKEND_V1

EXP_DIR = Path("experiments/multiscale")
EXP_DIR.mkdir(parents=True, exist_ok=True)
CFG_DIR = Path("configs/experiments/multiscale")
CFG_DIR.mkdir(parents=True, exist_ok=True)

CORA_EPOCHS = 40
MUTAG_EPOCHS = 30


def _cora_cfg(name: str, scales: list[str], fusion: str, hidden_dim: int = 16,
              seed: int = 42) -> dict:
    return {
        "_filename": f"m4_{name}_s{seed}",
        "seed": seed,
        "device": "cpu",
        "dataset": {
            "name": "cora",
            "task": "node_classification",
            "root": "data/raw",
            "split_seed": 42,
        },
        "model": {
            "type": "multiscale_qgcn",
            "hidden_dim": hidden_dim,
            "scales": scales,
            "scale_dim": 8,
            "fusion": fusion,
        },
        "quantum": dict(QBACKEND_V1),          # frozen Stage-3 backend, restated
        "training": {
            "epochs": CORA_EPOCHS,
            "learning_rate": 0.05,
            "weight_decay": 5.0e-4,
            "patience": 15,
            "optimizer": "adam",
        },
        "experiment": {
            "name": f"m4_{name}_s{seed}",
            "output_dir": str(EXP_DIR),
        },
    }


def _mutag_cfg(name: str, scales: list[str], fusion: str, hidden_dim: int = 12,
               seed: int = 42) -> dict:
    return {
        "_filename": f"m4g_{name}_s{seed}",
        "seed": seed,
        "device": "cpu",
        "dataset": {
            "name": "mutag",
            "task": "graph_classification",
            "root": "data/raw",
            "split_seed": 42,
            "validation_split": 0.2,
            "test_split": 0.2,
        },
        "model": {
            "type": "multiscale_qgcn",
            "hidden_dim": hidden_dim,
            "scales": scales,
            "scale_dim": 8,
            "fusion": fusion,
        },
        "quantum": dict(QBACKEND_V1),
        "training": {
            "epochs": MUTAG_EPOCHS,
            "learning_rate": 0.05,
            "weight_decay": 5.0e-4,
            "patience": 10,
            "batch_size": 16,
            "optimizer": "adam",
        },
        "experiment": {
            "name": f"m4g_{name}_s{seed}",
            "output_dir": str(EXP_DIR),
        },
    }


def cora_matrix(seeds):
    full = ("h0", "h1", "h2", "hg")
    return [
        ("gcn_baseline",        _cora_cfg("gcn_baseline", ["h0"], "concat", 16, 42),
         # not actually multiscale — use BasicQGCN; handled in main loop
         ) if False else None,
    ] or []  # placeholder; actual list built below

# Simplified: build matrix directly
CORA_VARIANTS = [
    ("gcn_baseline",  None,                         16,  False),  # uses classical GCN
    ("basic_qgcn",    None,                         16,  True),   # BasicQGCN + qbackend_v1
    ("ms_h0",         ("h0",),                      16,  True),
    ("ms_h0_h1",      ("h0", "h1"),                16,  True),
    ("ms_h0_h1_h2",   ("h0", "h1", "h2"),         16,  True),
    ("ms_h0_hg",      ("h0", "hg"),                16,  True),
    ("ms_full",       ("h0", "h1", "h2", "hg"),    16,  True),
    ("ms_full_mean",  ("h0", "h1", "h2", "hg"),    16,  True),
    ("pmatched_ctrl", None,                         32,  True),   # BasicQGCN wider
]

MUTAG_VARIANTS = [
    ("basic_qgcn",   None,                         12,  True),
    ("ms_h0",        ("h0",),                      12,  True),
    ("ms_h0_h1",     ("h0", "h1"),                12,  True),
    ("ms_h0_h1_h2",  ("h0", "h1", "h2"),         12,  True),
    ("ms_full",      ("h0", "h1", "h2", "hg"),    12,  True),
    ("pmatched_ctrl", None,                         24,  True),
]


def build_cora_configs(seeds: list[int]):
    out = []
    for tag, scales, hidden, is_q in CORA_VARIANTS:
        for s in seeds:
            if tag == "gcn_baseline":
                out.append(_classical_gcn_cfg(tag, s, hidden))
            else:
                cfg = _cora_cfg(tag, scales, "concat" if "mean" not in tag else "mean",
                                 hidden_dim=hidden, seed=s)
                cfg["_filename"] = f"m4_cora_{tag}_s{s}"
                cfg["experiment"]["name"] = cfg["_filename"]
                out.append(cfg)
    return out


def build_mutag_configs(seeds: list[int]):
    out = []
    for tag, scales, hidden, is_q in MUTAG_VARIANTS:
        for s in seeds:
            if tag == "gcn_baseline":
                continue
            cfg = _mutag_cfg(tag, scales, "concat", hidden_dim=hidden, seed=s)
            cfg["_filename"] = f"m4_mutag_{tag}_s{s}"
            cfg["experiment"]["name"] = cfg["_filename"]
            out.append(cfg)
    return out


def _classical_gcn_cfg(tag, seed, hidden_dim):
    return {
        "_filename": f"m4_cora_{tag}_s{seed}",
        "seed": seed,
        "device": "cpu",
        "dataset": {
            "name": "cora",
            "task": "node_classification",
            "root": "data/raw",
            "split_seed": 42,
        },
        "model": {
            "type": "gcn",
            "hidden_dim": hidden_dim,
            "num_layers": 2,
            "dropout": 0.5,
            "activation": "relu",
            "pooling": "mean",
        },
        "training": {
            "epochs": 40,
            "learning_rate": 0.01,
            "weight_decay": 5.0e-4,
            "patience": 15,
            "optimizer": "adam",
        },
        "experiment": {
            "name": f"m4_cora_{tag}_s{seed}",
            "output_dir": str(EXP_DIR),
        },
    }


def _write_cfg(cfg: dict) -> tuple[Path, str]:
    """Write the YAML; return (path, name_key) for reporting."""
    name_key = cfg["_filename"]
    cfg = {k: v for k, v in cfg.items() if k != "_filename"}
    p = CFG_DIR / (name_key + ".yaml")
    p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return p, name_key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["cora", "mutag", "both"], default="both")
    ap.add_argument("--cora-seeds", nargs="*", type=int, default=[42, 43])
    ap.add_argument("--mutag-seeds", nargs="*", type=int, default=[42])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfgs = []
    if args.dataset in ("cora", "both"):
        cfgs += build_cora_configs(args.cora_seeds)
    if args.dataset in ("mutag", "both"):
        cfgs += build_mutag_configs(args.mutag_seeds)
    print(f"[matrix] {len(cfgs)} configs")
    if args.dry_run:
        for c in cfgs:
            print("  would-run:", c["_filename"])
        return

    from qgraph.training.runner import run_experiment

    started = time.time()
    for c in cfgs:
        path, name_key = _write_cfg(c)
        t0 = time.time()
        rd = run_experiment(path)
        dt = time.time() - t0
        print(f"[matrix] {name_key} -> {rd}  ({dt/60:.1f} min)")
        print(f"[matrix] elapsed total: {(time.time()-started)/60:.1f} min")


if __name__ == "__main__":
    main()
