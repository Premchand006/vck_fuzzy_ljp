"""M10 - outcome-lexicon probe (spec §6.8, §7.10). The phrase list is fixed in
configs/baselines.yaml (committed before running)."""
from __future__ import annotations

import re

import numpy as np
from sklearn.linear_model import LogisticRegression


def lexicon_counts(texts, phrases) -> np.ndarray:
    pats = [re.compile(r"\b" + re.escape(p) + r"\b", re.IGNORECASE) for p in phrases]
    return np.array([[len(p.findall(t)) for p in pats] for t in texts], dtype=float)


def fit_probe(Xtr, ytr, seed=2026):
    from ..utils.weights import class_weight_mode
    return LogisticRegression(C=1.0, max_iter=5000, random_state=seed,
                              class_weight=class_weight_mode()).fit(np.log1p(Xtr), ytr)


def probe_predict_proba(model, X):
    return model.predict_proba(np.log1p(X))
