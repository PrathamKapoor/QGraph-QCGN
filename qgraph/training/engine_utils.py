"""Training-loop utilities: history recording, early stopping, checkpoints."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import torch  # noqa: F401  (torch.save/load used below)


class HistoryRecorder:
    """Accumulates one row per epoch and writes CSV/JSON artifacts.

    Row keys are stable: epoch, train_loss, val_loss, train_metrics..., val_metrics...,
    elapsed_s. Metrics sub-dicts are flattened with a dot prefix to keep the flat CSV.
    """

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []
        self._t0 = time.perf_counter()

    def add(
        self,
        *,
        epoch: int,
        train_loss: float,
        val_loss: float | None,
        train_metrics: dict[str, float] | None = None,
        val_metrics: dict[str, float] | None = None,
        note: str = "",
    ) -> None:
        row: dict[str, Any] = {
            "epoch": int(epoch),
            "train_loss": float(train_loss),
            "val_loss": None if val_loss is None else float(val_loss),
            "elapsed_s": round(time.perf_counter() - self._t0, 3),
            "note": note,
        }
        for prefix, metrics in (("train", train_metrics), ("val", val_metrics)):
            for key, value in (metrics or {}).items():
                if isinstance(value, (int, float)) and key != "support_per_class":
                    row[f"{prefix}.{key}"] = float(value)
        self.rows.append(row)

    def to_csv(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames: list[str] = []
        for row in self.rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.rows)
        return path

    def to_json(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.rows, handle, indent=2)
        return path


class EarlyStopping:
    """Tracks validation loss; signals stop after ``patience`` non-improving epochs.

    Returns True on improvement so callers can snapshot the best checkpoint.
    """

    def __init__(self, patience: int, min_delta: float = 0.0) -> None:
        if patience < 1:
            raise ValueError(f"patience must be >= 1, got {patience}")
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.best_loss: float | None = None
        self._bad_epochs = 0
        self.best_epoch: int | None = None
        self.stopped_at_epoch: int | None = None

    def step(self, value: float, epoch: int) -> bool:
        improved = self.best_loss is None or value < self.best_loss - self.min_delta
        if improved:
            self.best_loss = float(value)
            self.best_epoch = int(epoch)
            self._bad_epochs = 0
            return True
        self._bad_epochs += 1
        if self._bad_epochs >= self.patience and self.stopped_at_epoch is None:
            self.stopped_at_epoch = int(epoch)
        return False

    @property
    def should_stop(self) -> bool:
        return self.stopped_at_epoch is not None


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    *,
    config_subset: dict[str, Any],
    epoch: int,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Save model state + the config needed to reconstruct it. Deliberately compact.

    Contains: model_state, config (allowlisted subset provided by caller), epoch, extra.
    Does NOT contain optimizer state or full data tensors.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": model.state_dict(),
        "model_class": getattr(model, "model_type_name", type(model).__name__),
        "config_subset": config_subset,
        "epoch": int(epoch),
        "saved_at_unix": time.time(),
        "extra": extra or {},
    }
    torch.save(payload, path)
    return path


def load_checkpoint_payload(path: str | Path) -> dict[str, Any]:
    """Load a checkpoint payload written by :func:`save_checkpoint` (map_location=cpu)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return torch.load(path, map_location="cpu", weights_only=False)


def restore_model_weights(model: torch.nn.Module, payload: dict[str, Any]) -> None:
    model.load_state_dict(payload["model_state"])


def rebuild_model_from_checkpoint(payload: dict[str, Any]) -> torch.nn.Module:
    """Reconstruct the model object from a checkpoint payload (Stage 2 registry).

    model_class strings map onto concrete classes; unknown names raise with the
    list of known classes so typos surface immediately.
    """
    import torch  # noqa: F811  (already imported at module scope)

    from qgraph.models.classical import GCNGraphClassifier, GCNNodeClassifier
    from qgraph.models.qgcn import BasicQGCNGraphClassifier, BasicQGCNNodeClassifier
    from qgraph.models.topology_qgcn import (
        TopologyQGCNGraphClassifier,
        TopologyQGCNNodeClassifier,
    )
    from qgraph.models.multiscale import (
        MultiScaleQGCNGraphClassifier,
        MultiScaleQGCNNodeClassifier,
    )

    registry = {
        "GCNNodeClassifier": GCNNodeClassifier,
        "GCNGraphClassifier": GCNGraphClassifier,
        "BasicQGCNNodeClassifier": BasicQGCNNodeClassifier,
        "BasicQGCNGraphClassifier": BasicQGCNGraphClassifier,
        "TopologyAwareQGCNNodeClassifier": TopologyQGCNNodeClassifier,
        "TopologyAwareQGCNGraphClassifier": TopologyQGCNGraphClassifier,
        "AdaptiveTopologyQGCNNodeClassifier": TopologyQGCNNodeClassifier,
        "AdaptiveTopologyQGCNGraphClassifier": TopologyQGCNGraphClassifier,
        "MultiScaleQGCNNodeClassifier": MultiScaleQGCNNodeClassifier,
        "MultiScaleQGCNGraphClassifier": MultiScaleQGCNGraphClassifier,
    }
    name = str(payload.get("model_class", ""))
    if name not in registry:
        raise ValueError(
            f"Unknown model_class '{name}' in checkpoint. Known: {sorted(registry)}"
        )
    cfg = dict(payload["config_subset"])
    if "model_type" in cfg:
        cls = registry[name]
        allowed = ("input_dim", "hidden_dim", "num_classes", "num_gcn_layers",
                   "dropout", "pooling", "quantum", "topology", "scales",
                   "scale_dim", "fusion")
        kwargs = {k: v for k, v in cfg.items() if k in allowed}
        is_node = name.endswith("NodeClassifier")
        is_topo = any(s in name for s in ("TopologyAware", "AdaptiveTopology"))
        if is_node and (is_topo or "MultiScale" in name):
            # Node members of topology/multiscale families don't accept pooling
            kwargs.pop("pooling", None)
        model = cls(**kwargs)
        adaptive_expected = name.startswith("Adaptive")
        adaptive_actual = bool(cfg.get("quantum", {}).get("adaptive", {})
                               .get("enabled", False))
        if adaptive_expected != adaptive_actual:
            raise ValueError(
                f"checkpoint model_class={name} disagrees with config adaptive flag "
                f"({adaptive_actual}); refusing ambiguous reconstruction."
            )
        model.load_state_dict(payload["model_state"])
        return model
    model = registry[name](**cfg)
    model.load_state_dict(payload["model_state"])
    return model
