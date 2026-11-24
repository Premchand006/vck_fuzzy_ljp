"""Class weighting (configs/base.yaml -> class_weight; decisions.md, 24 Nov 2026)."""
import numpy as np

from src.fuzzy.fdt import FuzzyDecisionTree
from src.utils.weights import class_weights, sample_weights


def test_balanced_weights_equalise_class_mass():
    y = np.array([0] * 62 + [1] * 38)
    w = sample_weights(y, "balanced")
    assert np.isclose(w[y == 0].sum(), w[y == 1].sum())
    assert np.isclose(w.sum(), len(y))
    assert np.allclose(class_weights(y, None), 1.0)


def _toy(seed=0, n=2000, p1=0.3):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < p1).astype(int)
    z = np.clip(0.5 + 0.15 * (2 * y - 1) + rng.normal(0, 0.3, n), 0, 1)   # weakly informative concept
    lo = np.clip(1 - 2 * z, 0, 1)
    hi = np.clip(2 * z - 1, 0, 1)
    MF = [np.stack([lo, 1 - lo - hi, hi], 1)]
    return MF, y


def test_none_is_unweighted_tree():
    MF, y = _toy()
    a = FuzzyDecisionTree(max_depth=2, min_support=5).fit(MF, y)
    b = FuzzyDecisionTree(max_depth=2, min_support=5, class_weight=None).fit(MF, y)
    assert np.allclose(a.predict_proba(MF), b.predict_proba(MF))
    assert np.isclose(a.N_total_, len(y))


def test_balanced_raises_minority_recall():
    MF, y = _toy()
    un = FuzzyDecisionTree(max_depth=2, min_support=5).fit(MF, y)
    bal = FuzzyDecisionTree(max_depth=2, min_support=5, class_weight="balanced").fit(MF, y)
    rec = lambda m: (m.predict_proba(MF).argmax(1)[y == 1] == 1).mean()  # noqa: E731
    assert rec(bal) > rec(un)
    assert np.isclose(bal.N_total_, len(y))
