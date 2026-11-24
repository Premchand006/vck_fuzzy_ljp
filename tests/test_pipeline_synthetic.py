"""End-to-end check of the modelling stack on a SYNTHETIC unit-test fixture (never a result):
wrapper fit/predict, pruning budgets, abstention, AURC, rule export and pickling."""
import pickle

import numpy as np

from src.abstain.scores import TypedAbstainer
from src.abstain.selective import aurc
from src.baselines.anfis import ANFIS, ColumnSelect
from src.eval.metrics import fast_macro_f1, macro_f1
from src.eval.stats import paired_bootstrap
from src.fuzzy.sklearn_wrapper import FDTClassifier
from src.pipeline import predict_budget


def _xy(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    Z = rng.uniform(0, 1, (n, 8))
    y = ((Z[:, 0] > 0.55) & (Z[:, 3] < 0.6) | (rng.uniform(size=n) < 0.1)).astype(int)
    return Z, y


def test_wrapper_end_to_end():
    Z, y = _xy()
    m = FDTClassifier(max_depth=4, min_support=10, features=[0, 1, 3, 5]).fit(Z, y)
    P = m.predict_proba(Z)
    assert np.allclose(P.sum(1), 1)
    for L in (3, 5, 9):
        Pl, nl = predict_budget(m, Z, L)
        assert nl <= L and np.allclose(Pl.sum(1), 1)
    ab = TypedAbstainer().fit_dev(m.tree_, m.memberships(Z))
    s = ab.scores(m.tree_, m.memberships(Z), 1, 1)
    correct = (P.argmax(1) == y).astype(float)
    assert 0 <= aurc(s["s_typed"], correct, np.arange(len(y))) <= 1
    m2 = pickle.loads(pickle.dumps(m))
    assert np.allclose(m2.predict_proba(Z), P)
    crisp = FDTClassifier(max_depth=4, min_support=10, crisp=True).fit(Z, y)
    assert set(np.unique(crisp.predict(Z))) <= {0, 1}


def test_fast_macro_f1_matches_sklearn():
    rng = np.random.default_rng(1)
    for _ in range(20):
        y, p = rng.integers(0, 2, 200), rng.integers(0, 2, 200)
        assert abs(fast_macro_f1(y, p) - macro_f1(y, p)) < 1e-12


def test_bootstrap_directions():
    r = paired_bootstrap(lambda i: 0.1 + 0 * len(i), 50, B=200)
    assert r["p_greater"] == 0.0 and r["p_less"] == 1.0


def test_anfis_pickles():
    Z, y = _xy(400)
    a = ColumnSelect(ANFIS(epochs=20).fit(Z[:, :2], y), [0, 1])
    b = pickle.loads(pickle.dumps(a))
    assert np.allclose(a.predict_proba(Z), b.predict_proba(Z))
