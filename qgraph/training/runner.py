"""Experiment runner: config -> seed -> data -> model -> train -> evaluate -> artifacts.

Every run writes into ``<output_dir>/<timestamp>_<experiment.name>/``:
    config.yaml    the fully-resolved configuration actually used
    summary.json   test metrics, best epoch, resource report, wall times
    history.csv    per-epoch losses/metrics (train + val)
    checkpoint.pt  best-validation model weights (+ minimal reconstruction info)

Results come exclusively from executed runs; nothing is cached or fabricated.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import torch

from qgraph.config.loader import load_experiment_config, load_yaml
from qgraph.data.loaders import load_dataset
from qgraph.data.stats import describe_graph_dataset, describe_node_data
from qgraph.data.validation import validate_graph_dataset, validate_node_data
from qgraph.evaluation.metrics import compute_classification_metrics
from qgraph.models.classical import GCNGraphClassifier, GCNNodeClassifier
from qgraph.models.qgcn import BasicQGCNGraphClassifier, BasicQGCNNodeClassifier
from qgraph.training.engine_utils import (
    HistoryRecorder,
    load_checkpoint_payload,
    restore_model_weights,
)
from qgraph.training.loops import (
    evaluate_graph_indices,
    evaluate_node_split,
    train_graph_classifier,
    train_node_classifier,
)
from qgraph.utils.seeding import resolve_device, set_seed


def _build_model(cfg: dict, *, input_dim: int, num_classes: int,
                 explicit_quantum: bool) -> torch.nn.Module:
    """Construct the model selected by model.type (Stage 2 dispatch).

    Valid types: gcn | qgcn | topology_qgcn | adaptive_topology_qgcn.
    Backward compatibility: a config without model.type resolves exactly as Stage 1 —
    'quantum' section present ⇒ qgcn, absent ⇒ gcn. Nothing is silently inferred
    beyond that documented mapping; unknown types raise ConfigError early.
    """
    from qgraph.errors import ConfigError
    from qgraph.models.topology_qgcn import (
        TopologyQGCNGraphClassifier,
        TopologyQGCNNodeClassifier,
    )

    m = cfg["model"]
    task = cfg["dataset"]["task"]
    seed = int(cfg.get("seed", 42))
    hidden_dim = int(m["hidden_dim"])
    has_own_quantum = isinstance(cfg.get("quantum"), dict)

    declared = m.get("type")
    if declared is None:
        # Stage-1-compatible inference (documented, tested):
        declared = "qgcn" if explicit_quantum else "gcn"
        if not explicit_quantum and has_own_quantum:
            # experiment file declares quantum but defaults were merged away?
            raise ConfigError(
                "model.type missing while the config contains a quantum section; "
                "declare model.type explicitly (gcn|qgcn|topology_qgcn|"
                "adaptive_topology_qgcn|multiscale_qgcn)."
            )
    declared = str(declared).strip().lower()
    valid = ("gcn", "qgcn", "topology_qgcn", "adaptive_topology_qgcn", "multiscale_qgcn")
    if declared not in valid:
        raise ConfigError(f"Unknown model.type '{declared}'. Valid: {valid}.")

    common = dict(input_dim=input_dim, hidden_dim=hidden_dim, num_classes=num_classes)
    layer_args = dict(num_layers=int(m["num_layers"]), dropout=float(m["dropout"]))
    adaptive_args = dict(num_gcn_layers=int(m["num_layers"]),
                         dropout=float(m["dropout"]))

    needs_quantum_section = declared in ("qgcn", "topology_qgcn", "adaptive_topology_qgcn")
    if declared == "gcn":
        if task == "node_classification":
            return GCNNodeClassifier(activation=str(m.get("activation", "relu")),
                                     **common, **layer_args)
        return GCNGraphClassifier(pooling=str(m.get("pooling", "mean")),
                                  activation=str(m.get("activation", "relu")),
                                  **common, **layer_args)

    if needs_quantum_section and not explicit_quantum:
        raise ConfigError(
            f"model.type='{declared}' requires an explicit quantum section in THIS "
            f"experiment file (quantum is opt-in by design; see PROJECT_DECISIONS D12)."
        )

    if declared == "qgcn":
        qcfg = cfg.get("quantum") or {}
        if task == "node_classification":
            return BasicQGCNNodeClassifier(quantum=qcfg, seed=seed, **common,
                                           **layer_args_renamed(layer_args))
        return BasicQGCNGraphClassifier(pooling=str(m.get("pooling", "mean")),
                                        quantum=qcfg, seed=seed, **common,
                                        **layer_args_renamed(layer_args))

    if declared == "multiscale_qgcn":
        from qgraph.models.multiscale import (
            MultiScaleQGCNGraphClassifier,
            MultiScaleQGCNNodeClassifier,
        )
        from qgraph.quantum.backends import QBACKEND_V1
        qcfg = dict(QBACKEND_V1)
        explicit_q = cfg.get("quantum")
        if explicit_q:
            for k, v in explicit_q.items():
                if k in qcfg and qcfg[k] != v:
                    raise ConfigError(
                        f"quantum.{k}={v!r} conflicts with frozen QBACKEND_V1 "
                        f"({qcfg[k]!r}); Stage 4 requires the Stage-3 backend."
                    )
        cls = (MultiScaleQGCNNodeClassifier if task == "node_classification"
               else MultiScaleQGCNGraphClassifier)
        ms_kwargs = dict(
            input_dim=input_dim, hidden_dim=hidden_dim, num_classes=num_classes,
            scales=tuple(m.get("scales") or ("h0", "h1", "h2", "hg")),
            scale_dim=int(m.get("scale_dim", 8)),
            fusion=str(m.get("fusion", "concat")),
            quantum=qcfg, seed=seed,
        )
        return cls(**ms_kwargs)

    topo_cfg = dict(cfg.get("topology") or {})
    qcfg = dict(cfg.get("quantum") or {})
    if declared in ("topology_qgcn", "adaptive_topology_qgcn"):
        adaptive_on = declared == "adaptive_topology_qgcn"
        eff_qcfg = {**qcfg}
        if adaptive_on:
            eff_ad = dict(eff_qcfg.get("adaptive") or {})
            eff_ad["enabled"] = True
            eff_qcfg["adaptive"] = eff_ad
        cls = (TopologyQGCNNodeClassifier if task == "node_classification"
               else TopologyQGCNGraphClassifier)
        topo_kwargs = dict(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            num_gcn_layers=int(m["num_layers"]),
            dropout=float(m["dropout"]),
            quantum=eff_qcfg,
            topology=topo_cfg,
            seed=seed,
        )
        if task == "graph_classification":
            topo_kwargs["pooling"] = str(m.get("pooling", "mean"))
        return cls(**topo_kwargs)

    raise ConfigError(
        f"Unknown model.type '{declared}'. Valid: gcn | qgcn | topology_qgcn | "
        f"adaptive_topology_qgcn."
    )


def layer_args_renamed(args: dict) -> dict:
    """BasicQGCN* classes use num_gcn_layers naming."""
    out = dict(args)
    out["num_gcn_layers"] = out.pop("num_layers")
    return out


def _inference_time(model, bundle, device) -> float:
    """Wall-clock of one full split evaluation (measured, not estimated)."""
    t0 = time.perf_counter()
    with torch.no_grad():
        if bundle.task == "node_classification":
            evaluate_node_split(model, bundle.data, bundle.data.test_mask, device=device)
        else:
            evaluate_graph_indices(model, bundle.data, bundle.split_indices["test"],
                                   batch_size=32, device=device)
    return time.perf_counter() - t0


def run_experiment(config_path: str | Path, *, output_dir: str | None = None,
                   config_overrides: dict | None = None) -> Path:
    """Execute one configured experiment end-to-end; returns its artifact directory.

    ``config_overrides`` (Stage 3 multi-seed support): top-level keys applied AFTER
    config load/validation-free merge — only 'seed' is currently meaningful, keeping
    per-seed artifacts fully independent (timestamped dirs; nothing overwritten).
    """
    cfg = load_experiment_config(config_path)
    for key, value in (config_overrides or {}).items():
        cfg[key] = value
    exp_cfg = cfg["experiment"]
    out_root = Path(output_dir or exp_cfg.get("output_dir", "experiments"))
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    run_dir = out_root / f"{timestamp}_{exp_cfg['name']}_s{cfg.get('seed', 42)}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1-2. seed & device ---------------------------------------------------
    set_seed(int(cfg.get("seed", 42)))
    device = resolve_device(str(cfg.get("device", "cpu")))
    t_total0 = time.perf_counter()

    # 3. dataset -----------------------------------------------------------
    bundle = load_dataset(dict(cfg["dataset"]))
    if bundle.task == "node_classification":
        validate_node_data(bundle.data, n_classes=bundle.num_classes)
        stats = describe_node_data(bundle.data)
    else:
        validate_graph_dataset(bundle.data, n_classes=bundle.num_classes)
        stats = describe_graph_dataset(bundle.data)
        stats["split_method"] = bundle.split_method
    print(f"[run] dataset '{bundle.name}': {json.dumps(stats)[:220]}")

    # 4-5. model & optimizer -----------------------------------------------
    if bundle.task == "node_classification":
        input_dim = int(bundle.data.x.shape[1])
    else:
        input_dim = int(bundle.data[0].x.shape[1])
    # Hybrid model ONLY if the experiment file itself declares a quantum section.
    # (Default-merging must never inject one: a config absent 'quantum' means
    # "classical baseline" by explicit contract, see configs/default.yaml note.)
    own_cfg = load_yaml(config_path)
    explicit_quantum = isinstance(own_cfg.get("quantum"), dict)
    model = _build_model(cfg, input_dim=input_dim, num_classes=bundle.num_classes,
                         explicit_quantum=explicit_quantum)
    resource_report = model.resource_report()
    # effective quantum backend (any model carrying a quantum module)
    qmod = getattr(model, "qlayer", None) or getattr(model, "quantum_module", None)
    if qmod is not None:
        resource_report["backend_effective"] = qmod.backend_name

    tr_cfg = cfg["training"]
    ckpt_path = run_dir / "checkpoint.pt"
    common = dict(
        epochs=int(tr_cfg["epochs"]),
        learning_rate=float(tr_cfg["learning_rate"]),
        weight_decay=float(tr_cfg.get("weight_decay", 0.0)),
        patience=int(tr_cfg.get("patience", 15)),
        optimizer_name=str(tr_cfg.get("optimizer", "adam")),
        device=device,
        log_every=max(1, int(tr_cfg.get("epochs", 30)) // 10),
    )

    # 6-7. train + final evaluation ----------------------------------------
    history = HistoryRecorder()
    t_train0 = time.perf_counter()
    if bundle.task == "node_classification":
        result = train_node_classifier(
            model, bundle.data, checkpoint_path=str(ckpt_path), **common
        )
        history.rows = result.pop("history_rows")
        test_loss, test_metrics = evaluate_node_split(model, bundle.data,
                                                      bundle.data.test_mask, device=device)
    else:
        result = train_graph_classifier(
            model, bundle.data, bundle.split_indices,
            batch_size=int(tr_cfg.get("batch_size", 32)),
            checkpoint_path=str(ckpt_path), seed=int(cfg.get("seed", 42)), **{
                k: v for k, v in common.items() if k != "log_every"} |
            {"log_every": max(1, int(tr_cfg["epochs"]) // 6)},
        )
        history.rows = result.pop("history_rows")
        test_loss, test_metrics = evaluate_graph_indices(
            model, bundle.data, bundle.split_indices["test"],
            batch_size=int(tr_cfg.get("batch_size", 32)), device=device)
    train_time = time.perf_counter() - t_train0

    # 8. checkpoint was saved at best-val during training; reload to prove integrity.
    payload = load_checkpoint_payload(ckpt_path)
    restore_model_weights(model, payload)

    inference_time_s = _inference_time(model, bundle, device)

    # 9-11. artifacts --------------------------------------------------------
    (run_dir / "config.yaml").write_text(
        json.dumps(cfg, indent=2), encoding="utf-8"
    )
    history.to_csv(run_dir / "history.csv")

    backend_info = None
    qmod = getattr(model, "qlayer", None) or getattr(model, "quantum_module", None)
    if qmod is not None:
        backend_info = {
            "backend": qmod.backend_name,
            "shots": None,
            "mode": qmod.spec.mode,
        }

    summary = {
        "experiment": exp_cfg["name"],
        "dataset_stats": stats,
        "best_val_loss": result["best_val_loss"],
        "best_epoch": result["best_epoch"],
        "early_stopped_at_epoch": result["early_stopped"],
        "trained_epochs": result["trained_epochs"],
        "test_loss": test_loss,
        "test_metrics": test_metrics,
        "resource_report": resource_report,
        "quantum_backend": backend_info,
        "wall_times_s": {
            "train": round(train_time, 3),
            "inference_full_test_split": round(inference_time_s, 3),
            "total": round(time.perf_counter() - t_total0, 3),
        },
        "environment": {
            "device": str(device),
            "torch": torch.__version__,
        },
        "checkpoint_epoch_used_for_test": payload["epoch"],
    }
    with open(run_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(f"[run] finished '{exp_cfg['name']}' -> {run_dir}")
    print(f"[run] test accuracy={test_metrics['accuracy']:.4f} "
          f"f1_macro={test_metrics['f1_macro']:.4f}")
    return run_dir


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run a QGraph experiment from a YAML config.")
    parser.add_argument("config", help="Path to experiment YAML, e.g. configs/experiments/gcn_cora.yaml")
    parser.add_argument("--output-dir", default=None, help="Override experiment.output_dir")
    args = parser.parse_args()
    run_experiment(args.config, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
