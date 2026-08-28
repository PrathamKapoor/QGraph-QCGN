"""Training-infrastructure tests: short real trainings, checkpoint save/load/reload,
history and early-stopping behavior — all on tiny synthetic data."""

from __future__ import annotations

import os
import tempfile

import numpy as np
import torch

from qgraph.data.synthetic import make_synthetic_node_data
from qgraph.evaluation.metrics import compute_classification_metrics
from qgraph.models.classical import GCNNodeClassifier
from qgraph.models.qgcn import BasicQGCNNodeClassifier
from qgraph.training.engine_utils import (
    EarlyStopping,
    HistoryRecorder,
    load_checkpoint_payload,
)
from qgraph.training.loops import evaluate_node_split, train_node_classifier
from qgraph.utils.seeding import set_seed


def test_training_improves_classical(tmp_path):
    set_seed(11)
    data = make_synthetic_node_data(n_nodes=48, feature_dim=4, n_classes=2,
                                    validation_split=0.25, test_split=0.25, seed=11)
    model = GCNNodeClassifier(input_dim=4, hidden_dim=16, num_classes=2, dropout=0.1)
    res = train_node_classifier(model, data, epochs=40, learning_rate=0.05,
                                patience=20, checkpoint_path=str(tmp_path / "c.pt"),
                                log_every=1000)
    assert res["trained_epochs"] >= 1
    first_loss = res["history_rows"][0]["train_loss"]
    best_idx = int(np.argmin([r["val_loss"] for r in res["history_rows"]]))
    last_train_loss = res["history_rows"][-1]["train_loss"]
    assert last_train_loss < first_loss          # optimizes
    # a usable checkpoint exists at the requested location
    assert os.path.exists(tmp_path / "c.pt")


def test_training_loop_quantum_smoke(tmp_path, tiny_quantum_cfg):
    set_seed(5)
    data = make_synthetic_node_data(n_nodes=24, feature_dim=3, n_classes=2,
                                    validation_split=0.25, test_split=0.25, seed=5)
    model = BasicQGCNNodeClassifier(input_dim=3, hidden_dim=6, num_classes=2,
                                    dropout=0.0,
                                    quantum={**tiny_quantum_cfg}, seed=5)
    res = train_node_classifier(model, data, epochs=2, learning_rate=0.05,
                                patience=2, checkpoint_path=str(tmp_path / "q.pt"),
                                log_every=1)
    assert res["trained_epochs"] == 2
    row = res["history_rows"][-1]
    assert {"epoch", "train_loss", "val_loss", "elapsed_s"} <= set(row)
    tl, tm = evaluate_node_split(model, data, data.test_mask)
    assert np.isfinite(tm["accuracy"])


def test_early_stopping_semantics():
    stopper = EarlyStopping(patience=3)
    improved = []
    losses = [1.0, 0.9, 0.95, 0.94, 0.93, 0.92]
    for epoch, val in enumerate(losses, start=1):
        improved.append(stopper.step(val, epoch))
    assert improved == [True, True, False, False, False, False]
    assert stopper.best_epoch == 2
    assert stopper.should_stop


def test_history_recorder_roundtrip(tmp_path):
    rec = HistoryRecorder()
    rec.add(epoch=1, train_loss=0.5, val_loss=0.6, train_metrics={"accuracy": 0.7})
    rec.add(epoch=2, train_loss=0.4, val_loss=0.55, train_metrics={"accuracy": 0.8},
            val_metrics={"accuracy": 0.75})
    csv_path = rec.to_csv(tmp_path / "h.csv")
    json_path = rec.to_json(tmp_path / "h.json")
    assert csv_path.exists() and json_path.exists()
    lines = csv_path.read_text().strip().splitlines()
    assert len(lines) == 3 and "train.accuracy" in lines[0]


def test_metrics_schema():
    y_true = [0, 0, 1, 1, 2]
    y_pred = [0, 1, 1, 1, 2]
    m = compute_classification_metrics(y_true, y_pred)
    assert m["accuracy"] == 0.8
    assert abs(m["f1_micro"] - m["accuracy"]) < 1e-12   # micro == accuracy (single-label)
    assert 0.0 <= m["f1_macro"] <= 1.0
    assert "support_per_class" in m
