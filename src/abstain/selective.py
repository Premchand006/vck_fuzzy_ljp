"""Selective-prediction metrics (spec §6.7)."""
from __future__ import annotations

import numpy as np


def _id_rank(ids) -> np.ndarray:
    _, inv = np.unique(np.asarray(ids).astype(str), return_inverse=True)
    return inv


def risk_curve(scores, correct, ids) -> np.ndarray:
    """Selective risk after k = 1..n examples ordered by descending score (ties by id)."""
    scores = np.asarray(scores, float)
    correct = np.asarray(correct, float)
    order = np.lexsort((_id_rank(ids), -scores))
    err = 1.0 - correct[order]
    return np.cumsum(err) / np.arange(1, len(err) + 1)


def aurc(scores, correct, ids) -> float:
    return float(risk_curve(scores, correct, ids).mean())


def aurc_oracle(correct) -> float:
    correct = np.asarray(correct, float)
    n, n_err = len(correct), int(round((1 - correct).sum()))
    err = np.r_[np.zeros(n - n_err), np.ones(n_err)]
    return float((np.cumsum(err) / np.arange(1, n + 1)).mean())


def eaurc(scores, correct, ids) -> float:
    return aurc(scores, correct, ids) - aurc_oracle(correct)


def threshold_for_coverage(dev_scores, coverage: float) -> float:
    if coverage >= 1.0:
        return -np.inf
    return float(np.quantile(np.asarray(dev_scores, float), 1.0 - coverage))


def acc_at_coverage(dev_scores, test_scores, test_correct, coverage: float) -> tuple[float, float]:
    """Threshold from DEV quantile; returns (selective accuracy, realised test coverage)."""
    thr = threshold_for_coverage(dev_scores, coverage)
    keep = np.asarray(test_scores) >= thr
    if keep.sum() == 0:
        return float("nan"), 0.0
    return float(np.asarray(test_correct)[keep].mean()), float(keep.mean())


def ece(conf, correct, n_bins: int = 15) -> float:
    conf = np.asarray(conf, float)
    correct = np.asarray(correct, float)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, bins[1:-1], right=True), 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)
