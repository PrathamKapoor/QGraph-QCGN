"""Stage 3 quantum-representation diagnostics.

Implements Phases H–L of docs/quantum_representation_study.md:
  extract_quantum_embeddings  pre-head embeddings + labels (+topology when applicable)
  collapse_diagnostics        per-dim var, mean pairwise / within / between class
                              distances, participation-ratio effective rank,
                              singular-value spectrum
  gradient_diagnostics        one real training step's per-group gradient stats
                              ("low-gradient regime" wording by contract)
  parameter_sensitivity       ||f(theta±eps)-f(theta)|| response per theta occurrence
  information_funnel          variance(H) -> variance(F=proj input to angles)
                              -> variance(z quant output)

All functions are pure diagnostics: no claims, only measurements.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from qgraph.evaluation.metrics import compute_classification_metrics  # noqa: F401


# ---------------------------------------------------------------------------
# Phase H — embedding extraction immediately before the prediction head
# ---------------------------------------------------------------------------


def _model_forward_embeddings(model, bundle, max_points: int | None = None):
    """Return (embeddings [n,d], labels [n], extra) with model in eval mode."""
    model.eval()
    data = bundle.data
    with torch.no_grad():
        if hasattr(model, "quantum_module"):           # TopologyQGCN family
            from qgraph.quantum.adaptive import AdaptiveQuantumLayer

            t = model._extract_topology(data.edge_index, int(data.x.shape[0]))
            h = model.trunk(data.x, data.edge_index)
            f = model.fusion(h, t)
            u = t if model.conditioning_input == "topology" else torch.cat([f, t], -1)
            qm = model.quantum_module
            if isinstance(qm, AdaptiveQuantumLayer):
                emb = qm(f, conditioning=u)
                # repr of the fusion output feeding the circuit:
                f_rep = f
            else:
                emb = qm(f)
                f_rep = f
            funnel = {
                "var_gcn_trunk_H": float(h.var().item()),
                "var_fused_F": float(f_rep.var().item()),
                "var_quantum_z": float(emb.var().item()),
            }
        elif hasattr(model, "qlayer"):                 # BasicQGCN family
            h = model.trunk(data.x, data.edge_index)
            emb = model.qlayer(h)
            funnel = {"var_gcn_trunk_H": float(h.var().item()),
                      "var_fused_F": None,
                      "var_quantum_z": float(emb.var().item())}
        else:                                          # classical GCN trunk as emb
            emb = model.trunk(data.x, data.edge_index)
            funnel = {"var_gcn_trunk_H": float(emb.var().item()),
                      "var_fused_F": None,
                      "var_quantum_z": None}
    return (emb.numpy(), data.y.numpy(), funnel)


def extract_quantum_embeddings(model, bundle, *, out_path: str | Path | None = None,
                               include_topology: bool = False) -> dict[str, Any]:
    emb, labels, funnel = _model_forward_embeddings(model, bundle)
    payload: dict[str, Any] = {
        "node_ids": list(range(len(labels))),
        "labels": [int(v) for v in labels],
        "embedding_dim": int(emb.shape[1]),
        "embeddings": [[round(float(v), 6) for v in row] for row in emb],
        "information_funnel": funnel,
        "seed_note": "model checkpoint state; see run config for seed",
    }
    if include_topology and hasattr(model, "feature_names"):
        from qgraph.data.topology import extract_topology_features

        t = extract_topology_features(bundle.data.edge_index,
                                      int(bundle.data.x.shape[0]),
                                      features=model.feature_names)
        payload["topology_features"] = [[round(float(v), 5) for v in row]
                                        for row in t.numpy()]
    if out_path is not None:
        path = Path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload))
    return payload


# ---------------------------------------------------------------------------
# Phase I — representation-collapse diagnostics
# ---------------------------------------------------------------------------


def collapse_diagnostics(emb: np.ndarray, labels: np.ndarray | None = None) -> dict:
    E = np.asarray(emb, dtype=float)
    n, d = E.shape
    centered = E - E.mean(0, keepdims=True)

    # pairwise distances
    diffs = centered[:, None, :] - centered[None, :, :]
    pdist = np.sqrt((diffs ** 2).sum(-1))
    iu = np.triu_indices(n, k=1)

    diag: dict[str, Any] = {
        "n_points": int(n),
        "embedding_dim": int(d),
        "mean_embedding_norm": round(float(np.linalg.norm(E, axis=1).mean()), 6),
        "per_dimension_variance": [round(float(v), 8) for v in E.var(0)],
        "mean_pairwise_distance": round(float(pdist[iu].mean()), 6),
    }

    # effective dimensionality: participation ratio of eigenvalues of covariance
    cov = (centered.T @ centered) / max(n - 1, 1)
    eigvals = np.clip(np.linalg.eigvalsh(cov), 0, None)
    lam_sum = float(eigvals.sum())
    er_eff = float((eigvals.sum() ** 2) / max((eigvals ** 2).sum(), 1e-24)) \
        if lam_sum > 0 else 0.0
    diag["effective_rank_participation_ratio"] = round(er_eff, 4)
    diag["singular_value_spectrum"] = [round(float(s), 6)
                                       for s in np.sqrt(np.flip(np.sort(eigvals)))]

    # near-constant-output detector (diagnostic only): dims whose variance ~ 0
    var_t = np.asarray(diag["per_dimension_variance"])
    diag["n_dimensions_with_var_below_1e_6"] = int((var_t < 1e-6).sum())

    if labels is not None and len(set(np.asarray(labels).tolist())) > 1:
        lab = np.asarray(labels)
        classes = sorted(set(lab.tolist()))
        within, between, count_w, count_b = [], [], 0, 0
        for i in range(n):
            for j in range(i + 1, n):
                dist = float(pdist[i, j])
                if lab[i] == lab[j]:
                    within.append(dist); count_w += 1
                else:
                    between.append(dist); count_b += 1
        diag["within_class_mean_distance"] = round(float(np.mean(within)), 6) \
            if count_w else None
        diag["between_class_mean_distance"] = round(float(np.mean(between)), 6) \
            if count_b else None
        if count_w and count_b:
            w, b = diag["within_class_mean_distance"], diag["between_class_mean_distance"]
            diag["separation_ratio_between_over_within"] = round(b / w, 4) if w else None
    return diag


# ---------------------------------------------------------------------------
# Phase J — gradient statistics from ONE REAL training step
# ---------------------------------------------------------------------------

GROUP_KEYS = {
    "quantum_theta": lambda m: [m.theta] if hasattr(m, "theta") else [],
}


def gradient_diagnostics(model, loss_value_and_backward) -> dict[str, Any]:
    """Run `loss_value_and_backward()` (must call .backward()) then summarize grads."""
    model.zero_grad(set_to_none=True)
    loss_value_and_backward()

    def group_of(name: str, param) -> str:
        n = name.lower()
        if "theta" in n or name.endswith("quantum_module.base.theta"):
            return "quantum_theta"
        if "projection" in n:
            return "projection"
        if "controller" in n or ".fc" in name:
            return "controller"
        if n.startswith("trunk"):
            return "trunk"
        if n.startswith("head") or "head" in n:
            return "classifier_head"
        if "fusion" in n:
            return "fusion"
        return "other"

    groups: dict[str, dict] = {}
    for name, p in model.named_parameters():
        g = group_of(name, p)
        entry = groups.setdefault(g, {
            "n_tensors": 0, "n_params": 0, "abs_values": []})
        entry["n_tensors"] += 1
        entry["n_params"] += p.numel()
        if p.grad is not None:
            gv = p.grad.detach().cpu().numpy().ravel()
            entry["abs_values"].append(np.abs(gv))

    summary: dict[str, Any] = {}
    for g, e in groups.items():
        if not e["abs_values"]:
            summary[g] = {"status": "no_grad"}
            continue
        allv = np.concatenate(e["abs_values"]) if e["abs_values"] else np.array([])
        summary[g] = {
            "n_params": e["n_params"],
            "mean_abs_grad": round(float(allv.mean()), 10),
            "median_abs_grad": round(float(np.median(allv)), 12),
            "max_abs_grad": round(float(allv.max()), 8),
            "std_abs_grad": round(float(allv.std()), 10),
            "frac_near_zero_below_1e-9": round(float((allv < 1e-9).mean()), 6),
        }
    return {"groups": summary,
            "terminology_note": "low-gradient regime describes magnitudes only; "
                                "no barren-plateau claim is implied."}


# ---------------------------------------------------------------------------
# Phase K — parameter sensitivity of the quantum output
# ---------------------------------------------------------------------------


def parameter_sensitivity(qmodule, x_ref: torch.Tensor, *, eps: float = 1e-2,
                          max_occurrences: int | None = 16) -> dict:
    """||E(theta+eps·e_k) − E(theta−eps·e_k)|| per occurrence k (qmodule forward only)."""
    import math as _math

    theta = qmodule.base.theta if hasattr(qmodule, "base") else qmodule.theta
    template = getattr(qmodule, "template", None)
    save = getattr(qmodule, "_template_save", None)
    if save is None and hasattr(qmodule, "base"):
        save = getattr(qmodule.base, "_template_save", None)
    schedule = getattr(qmodule, "schedule", None)
    backend = getattr(qmodule, "backend_name", "statevector")
    projection = getattr(qmodule, "projection",
                         getattr(getattr(qmodule, "base", None), "projection", None))

    def outputs(th_vec):
        from qgraph.quantum.bridge import param_shift_quantum

        with torch.no_grad():
            angles = _math.pi * torch.tanh(projection(x_ref))
            th = torch.as_tensor(th_vec, dtype=x_ref.dtype)
            return param_shift_quantum(angles, th, template, save,
                                       schedule, backend).numpy()

    t0 = theta.detach().cpu()
    base = outputs(t0.numpy())
    rows = []
    for k in range(int(theta.numel())):
        if max_occurrences is not None and k >= max_occurrences:
            break
        tp = t0.clone(); tp[k] += eps
        tm = t0.clone(); tm[k] -= eps
        ep, em = outputs(tp.numpy()), outputs(tm.numpy())
        rows.append({
            "occurrence": k,
            "l2_response": round(float(np.linalg.norm(ep - em)), 8),
            "mean_abs_response": round(float(np.abs(ep - em).mean()), 8),
        })
    resp = np.array([r["l2_response"] for r in rows]) if rows else np.array([0.0])
    return {
        "eps": eps,
        "per_occurrence": rows,
        "summary": {
            "min_l2_response": round(float(resp.min()), 8),
            "median_l2_response": round(float(np.median(resp)), 8),
            "max_l2_response": round(float(resp.max()), 8),
            "n_dead_like_below_1e-6": int((resp < 1e-6).sum()),
            "note": "response measured on a fixed reference batch; diagnostic only",
        },
    }


def collect_all_diagnostics(model, bundle, *, run_name: str,
                            out_dir: str | Path = "data/processed/analysis") -> dict:
    """Convenience wrapper: embeddings+collapse+funnel into one artifact set."""
    emb_payload = extract_quantum_embeddings(
        model, bundle, out_path=Path(out_dir) / f"embeddings_{run_name}.json",
        include_topology=True)
    emb = np.array(emb_payload["embeddings"])
    labels = np.array(emb_payload["labels"])
    col = collapse_diagnostics(emb, labels)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / f"collapse_{run_name}.json").write_text(json.dumps(col, indent=2))
    return {"embeddings": emb_payload, "collapse": col}
