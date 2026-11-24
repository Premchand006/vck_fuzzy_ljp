import numpy as np

from src.abstain.scores import TypedAbstainer, score_marg, score_typed
from src.abstain.selective import aurc, aurc_oracle, eaurc, ece
from src.eval.stats import mcnemar_exact
from src.fuzzy.fdt import FuzzyDecisionTree
from src.fuzzy.fuzzifier import StrongTriangularFuzzifier


def test_selective_oracle():
    rng = np.random.default_rng(0)
    correct = rng.uniform(size=500) < 0.7
    ids = np.arange(500)
    assert abs(eaurc(correct.astype(float), correct, ids)) < 1e-12
    assert aurc(correct.astype(float), correct, ids) == aurc_oracle(correct)


def test_constant_scores_aurc_close_to_error():
    rng = np.random.default_rng(1)
    correct = rng.uniform(size=4000) < 0.65
    a = aurc(np.zeros(4000), correct, rng.permutation(4000))
    assert abs(a - (1 - correct.mean())) < 0.03


def test_typed_00_equals_marg():
    rng = np.random.default_rng(2)
    Z = rng.uniform(0, 1, (600, 4))
    y = (Z[:, 0] + 0.2 * rng.normal(size=600) > 0.5).astype(int)
    MF = StrongTriangularFuzzifier("quantile", 3).fit(Z).transform(Z)
    t = FuzzyDecisionTree(max_depth=3, min_support=5).fit(MF, y)
    ab = TypedAbstainer().fit_dev(t, MF)
    s = ab.scores(t, MF, 0, 0)
    assert np.array_equal(s["s_typed"], s["s_marg"])
    assert np.array_equal(score_typed(s["s_marg"], np.ones(600), np.zeros(600), 0, 0), s["s_marg"])
    assert ((s["kappa"] >= 0) & (s["kappa"] <= 1)).all() and ((s["nu"] >= 0) & (s["nu"] < 1)).all()


def test_prop2_binary_equivalence():
    """margin, max-membership and -entropy induce the same ranking (Proposition 2)."""
    rng = np.random.default_rng(3)
    p1 = rng.uniform(size=300)
    mu = np.c_[1 - p1, p1]
    correct = rng.uniform(size=300) < 0.6
    ids = np.arange(300)
    H = -(mu * np.log(np.clip(mu, 1e-15, 1))).sum(1)
    a = [aurc(s, correct, ids) for s in (score_marg(mu), mu.max(1), -H)]
    assert np.allclose(a, a[0])


def test_mcnemar_symmetry():
    rng = np.random.default_rng(4)
    y = rng.integers(0, 2, 300)
    a, b = rng.integers(0, 2, 300), rng.integers(0, 2, 300)
    assert mcnemar_exact(y, a, b)["p"] == mcnemar_exact(y, b, a)["p"]


def test_abstain_type_zero_quantile():
    from src.abstain.scores import abstain_type
    kap = np.array([0.0, 0.0, 0.0, 0.4])
    nu = np.array([0.1, 0.9, 0.9, 0.9])
    t = abstain_type(kap, nu, k75=0.0, nu25=0.2)
    assert list(t) == ["low-evidence", "low-margin", "low-margin", "conflict"]


def test_ece_perfect():
    assert ece(np.ones(10), np.ones(10)) == 0.0
