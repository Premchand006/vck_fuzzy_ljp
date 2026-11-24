"""Predictive metrics (spec §12.1)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support


def predictive(y, yhat) -> dict:
    y, yhat = np.asarray(y), np.asarray(yhat)
    p, r, f, _ = precision_recall_fscore_support(y, yhat, labels=[0, 1], zero_division=0)
    cm = confusion_matrix(y, yhat, labels=[0, 1])
    return {"acc": accuracy_score(y, yhat), "macro_f1": f1_score(y, yhat, average="macro", zero_division=0),
            "prec_rej": p[0], "rec_rej": r[0], "f1_rej": f[0],
            "prec_acc": p[1], "rec_acc": r[1], "f1_acc": f[1],
            "tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1])}


def macro_f1(y, yhat) -> float:
    return float(f1_score(y, yhat, average="macro", zero_division=0))


def fast_macro_f1(y, yhat) -> float:
    """Binary macro-F1 in pure numpy (used inside bootstraps); equals sklearn with zero_division=0."""
    y, yhat = np.asarray(y), np.asarray(yhat)
    f = 0.0
    for c in (0, 1):
        tp = np.sum((yhat == c) & (y == c))
        fp = np.sum((yhat == c) & (y != c))
        fn = np.sum((yhat != c) & (y == c))
        d = 2 * tp + fp + fn
        f += 0.0 if d == 0 else 2 * tp / d
    return f / 2
