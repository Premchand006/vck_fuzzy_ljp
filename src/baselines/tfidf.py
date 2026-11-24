"""B1/B2 TF-IDF + LogReg / LinearSVM on full text (spec §9)."""
from __future__ import annotations

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from ..eval.metrics import macro_f1


def make_vectorizer(cfg: dict) -> TfidfVectorizer:
    return TfidfVectorizer(ngram_range=tuple(cfg["ngram_range"]), min_df=cfg["min_df"], max_df=cfg["max_df"],
                           sublinear_tf=cfg["sublinear_tf"], max_features=cfg["max_features"],
                           lowercase=True, dtype=np.float32)


def fit_select(kind: str, Xtr, ytr, Xdv, ydv, Cs, seed=2026):
    rows, best = [], None
    for C in Cs:
        if kind == "lr":
            m = LogisticRegression(C=C, max_iter=5000, solver="liblinear", random_state=seed).fit(Xtr, ytr)
        else:
            m = LinearSVC(C=C, random_state=seed, max_iter=20000).fit(Xtr, ytr)
        f = macro_f1(ydv, m.predict(Xdv))
        rows.append({"model": kind, "C": C, "dev_macro_f1": f})
        if best is None or f > best[0] + 1e-12:
            best = (f, m, C)
    model = best[1]
    if kind == "svm":
        # calibrated probabilities on train via 5-fold CV (monotone in decision_function for ranking)
        model = CalibratedClassifierCV(LinearSVC(C=best[2], random_state=seed, max_iter=20000),
                                       method="sigmoid", cv=5).fit(Xtr, ytr)
    return model, best[2], rows


def top_weighted_sentences(vec, lr, sentences: list[str], k: int) -> list[int]:
    """For alignment comparator 3: sentences with highest |sum of TF-IDF * LR weight|."""
    if not sentences:
        return []
    X = vec.transform(sentences)
    w = lr.coef_.ravel() if hasattr(lr, "coef_") else lr.calibrated_classifiers_[0].estimator.coef_.ravel()
    s = np.abs(X @ w)
    return list(np.argsort(-s)[:k])
