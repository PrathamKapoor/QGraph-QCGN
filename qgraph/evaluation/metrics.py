"""Classification metrics with a fixed machine-readable schema.

Averages are explicitly documented:
  - macro:    unweighted mean over classes (default headline for imbalanced sets)
  - micro:    globally counted TP/FP/FN (equals accuracy for single-label tasks)
  - weighted: class-frequency-weighted mean
Computed with scikit-learn's ``zero_division=0`` so absent classes don't crash runs;
per-class support travels alongside results when reported.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

METRIC_KEYS = (
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "precision_micro",
    "recall_micro",
    "f1_micro",
    "f1_weighted",
)


def compute_classification_metrics(
    y_true, y_pred, *, labels=None, include_confusion: bool = False
) -> dict[str, Any]:
    """Compute the standard metric block for integer class predictions.

    Returns a flat dict whose keys are stable across experiments (JSON-serializable).
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"y_true/y_pred shape mismatch: {y_true.shape} vs {y_pred.shape}")
    if y_true.size == 0:
        raise ValueError("Empty prediction set")

    all_labels = labels if labels is not None else sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    result: dict[str, Any] = {"n_samples": int(y_true.size)}

    # One per-class pass gives P/R/F1/support; aggregates are derived exactly:
    #   macro = unweighted class mean, weighted = support-weighted mean,
    #   micro = global counts == accuracy for single-label classification.
    p_c, r_c, f_c, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=all_labels, average=None, zero_division=0
    )
    supports = np.asarray(sup, dtype=float)
    total = float(supports.sum())
    result.update(
        accuracy=float((y_true == y_pred).mean()),
        precision_macro=float(np.mean(p_c)),
        recall_macro=float(np.mean(r_c)),
        f1_macro=float(np.mean(f_c)),
        precision_micro=float((y_true == y_pred).mean()),
        recall_micro=float((y_true == y_pred).mean()),
        f1_micro=float((y_true == y_pred).mean()),
        f1_weighted=float(np.dot(f_c, supports) / total),
        support_per_class={str(c): int(s) for c, s in zip(all_labels, sup)},
        precision_per_class={str(c): float(v) for c, v in zip(all_labels, p_c)},
        recall_per_class={str(c): float(v) for c, v in zip(all_labels, r_c)},
        f1_per_class={str(c): float(v) for c, v in zip(all_labels, f_c)},
    )
    if include_confusion:
        cm = confusion_matrix(y_true, y_pred, labels=all_labels)
        result["confusion_matrix"] = cm.astype(int).tolist()
        result["confusion_labels"] = [int(c) for c in all_labels]
    return result
