"""Reusable training loops for node- and graph-classification tasks.

One loop per task shape; both classical GCN and QGCN models satisfy the same forward
contracts, so training logic is never duplicated across classical/quantum models:

  node models:  model(data, mask=None) -> [n_selected_nodes, C]
  graph models: model(batched_data)    -> [batch_graphs, C]

Splits: node tasks use tensor masks on the single graph; graph tasks use explicit
integer index lists carried by the DatasetBundle ('train'/'val'/'test').
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from qgraph.evaluation.metrics import compute_classification_metrics
from qgraph.training.engine_utils import (
    EarlyStopping,
    HistoryRecorder,
    load_checkpoint_payload,
    restore_model_weights,
    save_checkpoint,
)

OPTIMIZERS = ("adam", "adamw", "sgd")


def _build_optimizer(name: str, parameters, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    name = name.lower()
    if name == "adam":
        return torch.optim.Adam(parameters, lr=lr, weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(parameters, lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Unknown optimizer '{name}'. Available: {OPTIMIZERS}")


def _metrics_or_none(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return compute_classification_metrics(y_true, y_pred)


# ---------------------------------------------------------------------------
# Node classification (single graph, mask-driven splits)
# ---------------------------------------------------------------------------


def train_node_classifier(
    model: nn.Module,
    data: Data,
    *,
    epochs: int,
    learning_rate: float,
    weight_decay: float = 0.0,
    optimizer_name: str = "adam",
    patience: int = 15,
    device: torch.device | str = "cpu",
    log_every: int = 10,
    checkpoint_path: str | None = None,
) -> dict[str, Any]:
    """Full-graph training with mask-based splits; returns summary incl. test metrics."""
    device = torch.device(device)
    model = model.to(device)
    data = data.to(device)
    optimizer = _build_optimizer(optimizer_name, model.parameters(), learning_rate, weight_decay)
    criterion = nn.CrossEntropyLoss()
    history = HistoryRecorder()
    stopper = EarlyStopping(patience=patience)

    best_ckpt = checkpoint_path  # may be None -> in-memory only fallback via state copy
    best_state: dict | None = None

    for epoch in range(1, epochs + 1):
        t_start = time.perf_counter()
        model.train()
        optimizer.zero_grad()
        logits = model(data, mask=data.train_mask)
        loss = criterion(logits, data.y[data.train_mask])
        loss.backward()
        optimizer.step()

        train_loss = float(loss.detach())
        train_metrics = _evaluate_node(model, data, data.train_mask, criterion)

        with torch.no_grad():
            model.eval()
            val_loss_t, val_metrics = _evaluate_node_with_loss(model, data, data.val_mask, criterion)
            val_loss = float(val_loss_t)

        improved = stopper.step(val_loss, epoch)
        if improved:
            if best_ckpt:
                save_checkpoint(
                    best_ckpt,
                    model,
                    config_subset=getattr(model, "config", {}),
                    epoch=epoch,
                    extra={"stage": "best_val", "val_loss": val_loss},
                )
            else:
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.add(
            epoch=epoch,
            train_loss=train_loss,
            val_loss=val_loss,
            train_metrics=train_metrics,
            val_metrics=val_metrics,
        )

        if epoch == 1 or epoch % log_every == 0 or stopper.should_stop:
            print(
                f"[node] epoch {epoch:3d} | train_loss {train_loss:.4f} | "
                f"val_loss {val_loss:.4f} | val_acc {val_metrics['accuracy']:.4f} | "
                f"{time.perf_counter() - t_start:.2f}s"
                + (" | early stop" if stopper.should_stop else "")
            )
        if stopper.should_stop:
            break

    # Restore best weights before final test evaluation.
    if best_ckpt and best_ckpt and stopper.best_epoch is not None:
        payload = load_checkpoint_payload(best_ckpt)
        restore_model_weights(model, payload)
    elif best_state is not None:
        model.load_state_dict(best_state)

    result = {
        "history_rows": history.rows,
        "best_val_loss": stopper.best_loss,
        "best_epoch": stopper.best_epoch,
        "early_stopped": stopper.stopped_at_epoch,
        "trained_epochs": len(history.rows),
    }
    return result


@torch.no_grad()
def evaluate_node_split(
    model: nn.Module, data: Data, mask: torch.Tensor, *, device="cpu"
) -> tuple[float, dict]:
    criterion = nn.CrossEntropyLoss()
    model = model.to(torch.device(device)).eval()
    data_dev = data.to(torch.device(device))
    loss, metrics = _evaluate_node_with_loss(model, data_dev, mask, criterion)
    return float(loss), metrics


def _evaluate_node(model, data, mask, criterion):  # train-time quick acc only? full metrics cheap on cpu
    _, metrics = _evaluate_node_with_loss(model, data, mask, criterion)
    return metrics


def _evaluate_node_with_loss(model, data, mask, criterion):
    model.eval()
    logits = model(data, mask=mask)
    y = data.y[mask]
    loss = criterion(logits, y).item()
    preds = logits.argmax(dim=-1).detach().cpu().numpy()
    metrics = compute_classification_metrics(y.detach().cpu().numpy(), preds)
    return loss, metrics


# ---------------------------------------------------------------------------
# Graph classification (batches of graphs from index-list splits)
# ---------------------------------------------------------------------------


class _GraphSubset(torch.utils.data.Dataset):
    def __init__(self, graphs: list[Data], indices: list[int]) -> None:
        self.graphs = graphs
        self.indices = list(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        return self.graphs[self.indices[i]]


def _make_loader(graphs, indices, batch_size, shuffle, seed_generator=None):
    ds = _GraphSubset(graphs, indices)
    g = None
    if shuffle and seed_generator is not None:
        g = torch.Generator()
        g.manual_seed(seed_generator.initial_seed())
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g)


def _seeded_generator(seed: int):
    g = torch.Generator()
    g.manual_seed(int(seed))
    return g


def train_graph_classifier(
    model: nn.Module,
    graphs: list[Data],
    split_indices: dict[str, list[int]],
    *,
    epochs: int,
    learning_rate: float,
    weight_decay: float = 0.0,
    batch_size: int = 32,
    optimizer_name: str = "adam",
    patience: int = 10,
    device: torch.device | str = "cpu",
    seed: int = 42,
    log_every: int = 5,
    checkpoint_path: str | None = None,
) -> dict[str, Any]:
    """Graph-level supervised training using proper graph labels via PyG batching."""
    device = torch.device(device)
    model = model.to(device)
    optimizer = _build_optimizer(optimizer_name, model.parameters(), learning_rate, weight_decay)
    criterion = nn.CrossEntropyLoss()
    history = HistoryRecorder()
    stopper = EarlyStopping(patience=patience)
    gen_holder = _SeedGenHolder(seed)

    best_ckpt = checkpoint_path
    best_state: dict | None = None

    for epoch in range(1, epochs + 1):
        t_start = time.perf_counter()
        gen_holder.advance()
        loader = _make_loader(graphs, split_indices["train"], batch_size, True, gen_holder)

        model.train()
        running_loss, n_batches = 0.0, 0
        all_preds, all_true = [], []
        for batch in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            logits = model(batch)  # graph labels expected here — enforced below
            loss = criterion(logits, batch.y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.detach()) * batch.num_graphs
            n_batches += 1
            all_preds.extend(logits.argmax(-1).cpu().tolist())
            all_true.extend(batch.y.cpu().tolist())
        train_loss = running_loss / max(len(split_indices["train"]), 1)
        train_metrics = _metrics_or_none(np.array(all_true), np.array(all_preds))

        val_loss, val_metrics = evaluate_graph_indices(model, graphs, split_indices["val"],
                                                       batch_size=batch_size, device=device)

        improved = stopper.step(val_loss, epoch)
        if improved:
            if best_ckpt:
                save_checkpoint(best_ckpt, model, config_subset=getattr(model, "config", {}),
                                epoch=epoch, extra={"stage": "best_val", "val_loss": val_loss})
            else:
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.add(epoch=epoch, train_loss=train_loss, val_loss=val_loss,
                    train_metrics=train_metrics, val_metrics=val_metrics)

        if epoch == 1 or epoch % log_every == 0 or stopper.should_stop:
            print(f"[graph] epoch {epoch:3d} | train_loss {train_loss:.4f} | val_loss {val_loss:.4f}"
                  f" | val_acc {val_metrics['accuracy']:.4f} | {time.perf_counter()-t_start:.2f}s"
                  + (" | early stop" if stopper.should_stop else ""))
        if stopper.should_stop:
            break

    if best_ckpt and stopper.best_epoch is not None:
        payload = load_checkpoint_payload(best_ckpt)
        restore_model_weights(model, payload)
    elif best_state is not None:
        model.load_state_dict(best_state)

    return {
        "history_rows": history.rows,
        "best_val_loss": stopper.best_loss,
        "best_epoch": stopper.best_epoch,
        "early_stopped": stopper.stopped_at_epoch,
        "trained_epochs": len(history.rows),
    }


class _SeedGenHolder:
    """Epoch-varying seeds so shuffled loaders differ across epochs but reproducibly."""

    def __init__(self, seed: int) -> None:
        self.seed = int(seed)
        self._epoch = 0

    def advance(self) -> None:
        self._epoch += 1

    def initial_seed(self) -> int:
        return self.seed + 1009 * self._epoch


@torch.no_grad()
def evaluate_graph_indices(
    model, graphs, indices, *, batch_size: int = 32, device="cpu"
) -> tuple[float, dict]:
    device = torch.device(device)
    was_training = model.training
    model = model.to(device).eval()
    loader = DataLoader(_GraphSubset(graphs, list(indices)), batch_size=batch_size, shuffle=False)
    criterion = nn.CrossEntropyLoss()
    total, preds, trues = 0.0, [], []
    for batch in loader:
        batch = batch.to(device)
        logits = model(batch)
        total += criterion(logits, batch.y).item() * batch.num_graphs
        preds.extend(logits.argmax(-1).cpu().tolist())
        trues.extend(batch.y.cpu().tolist())
    metrics = _metrics_or_none(np.array(trues), np.array(preds))
    model.train(was_training)
    return total / max(len(indices), 1), metrics
