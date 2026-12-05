"""Evaluation metrics used in the manuscript."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import matthews_corrcoef, roc_auc_score


def classification_metrics(y_true, y_pred, y_score=None) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    out = {
        "accuracy": (tp + tn) / max(1, len(y_true)),
        "recall": tp / max(1, tp + fn),
        "fpr": fp / max(1, fp + tn),
        "precision": tp / max(1, tp + fp),
        "mcc": float(matthews_corrcoef(y_true, y_pred)) if len(set(y_true)) > 1 else 0.0,
    }
    if y_score is not None and len(set(y_true)) > 1:
        out["auc"] = float(roc_auc_score(y_true, y_score))
    return out


def line_coverage(covered: set, total: int) -> float:
    return 100.0 * len(covered) / max(1, total)


def valid_ratio(outcomes: list[str]) -> float:
    if not outcomes:
        return 0.0
    return 100.0 * sum(o != "invalid" for o in outcomes) / len(outcomes)


def defect_escape_rate(detected: list[bool]) -> float:
    if not detected:
        return 0.0
    return 100.0 * sum(not d for d in detected) / len(detected)
