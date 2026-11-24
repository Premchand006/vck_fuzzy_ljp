"""Statistical tests (spec §12.5): exact McNemar, paired bootstrap, Holm, 5x2cv."""
from __future__ import annotations

from typing import Callable

import numpy as np


def mcnemar_exact(y, pred_a, pred_b) -> dict:
    from statsmodels.stats.contingency_tables import mcnemar
    y = np.asarray(y)
    ca, cb = np.asarray(pred_a) == y, np.asarray(pred_b) == y
    table = [[int(np.sum(ca & cb)), int(np.sum(ca & ~cb))],
             [int(np.sum(~ca & cb)), int(np.sum(~ca & ~cb))]]
    res = mcnemar(table, exact=True)
    return {"b01": table[0][1], "b10": table[1][0], "p": float(res.pvalue)}


def paired_bootstrap(stat: Callable[[np.ndarray], float], n: int, B: int = 10000, seed: int = 2026,
                     alpha: float = 0.05, margin: float = 0.0) -> dict:
    """stat(idx) -> difference d = A - B on resampled indices (percentile CI).

    p_greater: bootstrap p-value for the alternative d > margin  (= share of resamples with d <= margin)
    p_less:    bootstrap p-value for the alternative d < margin  (= share of resamples with d >= margin)
    p_two_sided: 2 * min(p_greater, p_less) at margin 0.
    """
    rng = np.random.default_rng(seed)
    point = stat(np.arange(n))
    boots = np.empty(B)
    for b in range(B):
        boots[b] = stat(rng.integers(0, n, n))
    lo, hi = np.nanpercentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"diff": float(point), "ci_lo": float(lo), "ci_hi": float(hi), "margin": margin,
            "p_greater": float(np.mean(boots <= margin)), "p_less": float(np.mean(boots >= margin)),
            "p_two_sided": float(min(1.0, 2 * min(np.mean(boots <= 0), np.mean(boots >= 0))))}


def holm(pvals) -> np.ndarray:
    from statsmodels.stats.multitest import multipletests
    p = np.asarray(pvals, float)
    mask = ~np.isnan(p)
    out = np.full_like(p, np.nan)
    if mask.any():
        out[mask] = multipletests(p[mask], method="holm")[1]
    return out


def five_by_two_cv(est_a, est_b, X, y, seed: int = 2026, scoring: str = "accuracy") -> dict:
    from mlxtend.evaluate import paired_ttest_5x2cv
    t, p = paired_ttest_5x2cv(estimator1=est_a, estimator2=est_b, X=X, y=y, random_seed=seed, scoring=scoring)
    return {"t": float(t), "p": float(p)}
