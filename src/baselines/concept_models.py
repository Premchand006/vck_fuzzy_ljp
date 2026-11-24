"""B0 and B3-B7 on concept vectors + dev-selection helpers (spec §9-10)."""
from __future__ import annotations

import itertools
import warnings

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from ..eval.metrics import macro_f1
from ..utils.weights import class_weight_mode


def complexity_of(model) -> dict:
    if isinstance(model, LogisticRegression):
        return {"n_params": int(np.sum(np.abs(model.coef_) > 1e-10)), "kind": "nnz"}
    if isinstance(model, DecisionTreeClassifier):
        return {"n_rules": int(model.get_n_leaves()), "depth": int(model.get_depth()), "kind": "leaves"}
    if isinstance(model, RandomForestClassifier):
        return {"n_rules": int(sum(e.get_n_leaves() for e in model.estimators_)), "kind": "leaves(total)"}
    if isinstance(model, HistGradientBoostingClassifier):
        return {"n_rules": int(sum(p.nodes["is_leaf"].sum() for it in model._predictors for p in it)),
                "kind": "leaves(total)"}
    if hasattr(model, "complexity"):
        return model.complexity()
    if hasattr(model, "get_n_leaves"):            # e.g. fuzzytree
        return {"n_rules": int(model.get_n_leaves()), "kind": "leaves"}
    return {}


def _size(model) -> float:
    c = complexity_of(model)
    return c.get("n_rules", c.get("n_params", 0))


def select_on_dev(make, grid: dict, Xtr, ytr, Xdv, ydv, seed=2026, fit_kw: dict | None = None):
    """Exhaustive grid; best dev macro-F1, ties -> lower complexity. Returns (model, params, table).
    fit_kw is passed to .fit (e.g. sample_weight for models without a class_weight argument)."""
    keys = list(grid)
    rows, best = [], None
    for vals in itertools.product(*[grid[k] for k in keys]):
        params = dict(zip(keys, vals))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = make(**params).fit(Xtr, ytr, **(fit_kw or {}))
        except Exception as e:  # noqa: BLE001 (invalid combos such as l1 + lbfgs)
            rows.append({**params, "dev_macro_f1": np.nan, "error": str(e)[:80]})
            continue
        f = macro_f1(ydv, m.predict(Xdv))
        size = _size(m)
        rows.append({**params, "dev_macro_f1": f, "size": size})
        key = (round(f, 10), -size)
        if best is None or key > best[0]:
            best = (key, m, params)
    return best[1], best[2], rows


def make_majority(**_):
    return DummyClassifier(strategy="most_frequent")


def make_logreg(C=1.0, penalty="l2", seed=2026):
    solver = "liblinear" if penalty == "l1" else "lbfgs"
    return LogisticRegression(C=C, penalty=penalty, solver=solver, max_iter=5000, random_state=seed,
                              class_weight=class_weight_mode())


def make_cart(max_depth=None, min_samples_leaf=1, max_leaf_nodes=None, seed=2026):
    return DecisionTreeClassifier(criterion="gini", max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                                  max_leaf_nodes=max_leaf_nodes, random_state=seed,
                                  class_weight=class_weight_mode())


def make_rf(max_features="sqrt", min_samples_leaf=1, n_estimators=500, seed=2026):
    return RandomForestClassifier(n_estimators=n_estimators, max_features=max_features,
                                  min_samples_leaf=min_samples_leaf, n_jobs=-1, random_state=seed,
                                  class_weight=class_weight_mode())


def make_hgb(learning_rate=0.1, max_depth=None, max_iter=300, seed=2026):
    return HistGradientBoostingClassifier(learning_rate=learning_rate, max_depth=max_depth, max_iter=max_iter,
                                          early_stopping=True, random_state=seed,
                                          class_weight=class_weight_mode())


def logreg_with_nnz(Xtr, ytr, Xdv, ydv, k: int, seed=2026):
    """L1 logistic regression with at most k non-zero coefficients; among C values on a fine path
    giving nnz <= k, pick the best dev macro-F1 (ties -> fewer nnz)."""
    best = None
    for C in np.logspace(-4, 2, 61):
        m = make_logreg(C, "l1", seed).fit(Xtr, ytr)
        nnz = int(np.sum(np.abs(m.coef_) > 1e-10))
        if nnz == 0 or nnz > k:
            continue
        f = macro_f1(ydv, m.predict(Xdv))
        key = (round(f, 10), -nnz)
        if best is None or key > best[0]:
            best = (key, m, C, nnz)
    if best is None:
        return None, None, 0
    return best[1], best[2], best[3]
