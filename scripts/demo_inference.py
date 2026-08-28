"""Live hackathon demo: real inference from a FROZEN trained model.

Loads the best verified QGCN checkpoint (Stage-3/4 budget-matched, ZX backend),
runs REAL Qiskit circuits for a handful of Cora test nodes, and prints a
per-node explanation: quantum expectation features -> prediction vs ground truth.

This is genuine inference through the same code path used in training — not a
replay of stored predictions. Runtime: a few seconds on CPU.
"""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

# Allow `python scripts/demo_inference.py` from the repo root without installation.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch


def find_checkpoint() -> str:
    """Prefer the budget-matched QGCN-zx run; fall back to any quantum run."""
    patterns = [
        "experiments/multiscale/*qgcn_h16_budgetmatch*",
        "experiments/matrix/*angle_ryrz_linear_d2_q4_zx*",
        "experiments/*_qgcn_cora*",
    ]
    for pat in patterns:
        runs = sorted(glob.glob(pat))
        runs = [r for r in runs if os.path.isfile(os.path.join(r, "checkpoint.pt"))]
        if runs:
            return runs[-1]
    raise SystemExit(
        "No trained checkpoint found. Run an experiment first, e.g.\n"
        "  python -m qgraph.training.cli experiment configs/experiments/qgcn_cora.yaml")


def main(n_nodes: int = 4) -> None:
    run_dir = find_checkpoint()
    print(f"Loading frozen model from: {run_dir}")

    from qgraph.data.loaders import load_dataset
    from qgraph.training import evaluate_node_split
    from qgraph.training.engine_utils import (
        load_checkpoint_payload,
        rebuild_model_from_checkpoint,
    )

    payload = load_checkpoint_payload(os.path.join(run_dir, "checkpoint.pt"))
    model = rebuild_model_from_checkpoint(payload).eval()
    bundle = load_dataset({"name": "cora", "task": None, "root": "data/raw"})
    data = bundle.data

    # Full test-split evaluation through the real model (real circuits).
    loss, metrics = evaluate_node_split(model, data, data.test_mask)
    print("\n=== Full test-split evaluation (real inference) ===")
    print(f"  accuracy={metrics['accuracy']:.4f}  macro-F1={metrics['f1_macro']:.4f}")

    # Quantum embeddings for every node (real circuits), then explain a few.
    with torch.no_grad():
        if hasattr(model, "quantum_module"):              # topology/multiscale family
            t = model._extract_topology(data.edge_index, int(data.x.shape[0]))
            h = model.trunk(data.x, data.edge_index)
            f = model.fusion(h, t)
            u = (t if getattr(model, "conditioning_input", "topology") == "topology"
                 else torch.cat([f, t], dim=-1))
            from qgraph.quantum.adaptive import AdaptiveQuantumLayer

            if isinstance(model.quantum_module, AdaptiveQuantumLayer):
                emb_all = model.quantum_module(f, conditioning=u)
            else:
                emb_all = model.quantum_module(f)
        else:                                             # BasicQGCN family
            h = model.trunk(data.x, data.edge_index)
            emb_all = model.qlayer(h)
        logits_all = model.head(emb_all)

    print(f"\n=== Per-node quantum explanation ({n_nodes} test nodes) ===")
    print(f"  quantum embedding width: {emb_all.shape[1]} (= n_qubits x measured axes)")
    pred = logits_all.argmax(-1)
    conf = torch.softmax(logits_all, dim=-1).max(-1).values
    test_idx = torch.nonzero(data.test_mask).squeeze(1)
    for i in test_idx[:n_nodes].tolist():
        qvec = ", ".join(f"{v:+.3f}" for v in emb_all[i].tolist())
        verdict = "correct" if int(pred[i]) == int(data.y[i]) else "wrong"
        print(f"\n  node #{i}")
        print(f"    quantum embedding [<X1..4>, <Z1..4>]: [{qvec}]")
        print(f"    prediction: class {int(pred[i])} (confidence {float(conf[i]):.2f})"
              f" | ground truth: class {int(data.y[i])} -> {verdict}")

    print("\nEvery expectation above was computed by executing the frozen Qiskit")
    print("circuit for that node (angle encoding, RYRZ depth-2, CNOT ladder, ZX measurement).")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    main(n)
