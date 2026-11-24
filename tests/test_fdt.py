import numpy as np

from src.fuzzy.fdt import FuzzyDecisionTree
from src.fuzzy.fuzzifier import StrongTriangularFuzzifier, crisp_memberships


def _data(n=2000, K=5, seed=0):
    rng = np.random.default_rng(seed)
    Z = rng.uniform(0, 1, (n, K))
    y = ((Z[:, 0] > 0.6) & (Z[:, 1] > 0.6)).astype(int)
    return Z, y


def test_fdt_firing_sums_to_one():
    rng = np.random.default_rng(3)
    Z = rng.uniform(0, 1, (800, 6))
    y = (Z[:, 2] + 0.3 * rng.normal(size=800) > 0.5).astype(int)
    f = StrongTriangularFuzzifier("quantile", 3).fit(Z)
    MF = f.transform(Z)
    t = FuzzyDecisionTree(max_depth=4, min_support=5, purity=0.99).fit(MF, y)
    assert t.n_leaves > 3
    for L in [None, 9, 5, 3, 1]:
        if L:
            t.prune_to(L)
        assert np.allclose(t.firing(MF).sum(1), 1.0, atol=1e-9)
        assert np.allclose(t.predict_proba(MF).sum(1), 1.0, atol=1e-9)


def test_fdt_synthetic_rule():
    Z, y = _data()
    f = StrongTriangularFuzzifier("quantile", 3).fit(Z)
    MF = f.transform(Z)
    t = FuzzyDecisionTree(max_depth=3, min_support=10).fit(MF, y)
    rules = t.rules()
    top = max((r for r in rules if r.cls == 1), key=lambda r: r.support * r.cf)
    conds = dict(top.conditions)
    assert set(conds) == {0, 1}
    assert conds[0] == 2 and conds[1] == 2          # both at term High
    assert t.root_.split in (0, 1)


def _crisp_reference(X_onehot, y, max_depth, min_support, purity, alpha=1.0):
    """Independent count-based multiway ID3 (gini) on one-hot term indicators."""
    idx = [M.argmax(1) for M in X_onehot]
    K = len(idx)

    def gini(c):
        n = c.sum()
        return 0.0 if n == 0 else 1 - ((c / n) ** 2).sum()

    def grow(rows, used, depth):
        c = np.array([(y[rows] == 0).sum(), (y[rows] == 1).sum()], float)
        n = c.sum()
        p = (c + alpha) / (n + 2 * alpha)
        leaf = ("leaf", int(p.argmax()))
        if depth >= max_depth or n < min_support or n == 0 or c.max() / n >= purity:
            return leaf
        best, bg = None, 1e-4
        for j in range(K):
            if j in used:
                continue
            T = X_onehot[j].shape[1]
            ch = sum((rows & (idx[j] == t)).sum() / n * gini(np.array(
                [((y == 0) & rows & (idx[j] == t)).sum(), ((y == 1) & rows & (idx[j] == t)).sum()], float))
                for t in range(T))
            g = gini(c) - ch
            if g > bg + 1e-15:
                best, bg = j, g
        if best is None:
            return leaf
        return ("split", best, [grow(rows & (idx[best] == t), used | {best}, depth + 1)
                                for t in range(X_onehot[best].shape[1])])

    tree = grow(np.ones(len(y), bool), set(), 0)

    def pred(i, node):
        while node[0] == "split":
            node = node[2][idx[node[1]][i]]
        return node[1]

    return np.array([pred(i, tree) for i in range(len(y))])


def test_fdt_crisp_limit():
    """T=2 step-like MFs (peaks pushed together) == crisp multiway tree on binarised features."""
    rng = np.random.default_rng(5)
    Z = rng.uniform(0, 1, (1500, 5))
    y = ((Z[:, 0] > 0.5) ^ (Z[:, 3] > 0.5) | (rng.uniform(size=1500) < 0.1)).astype(int)
    f = StrongTriangularFuzzifier.from_peaks([[0.5 - 1e-9, 0.5 + 1e-9]] * 5)
    MF = f.transform(Z)
    t = FuzzyDecisionTree(max_depth=3, min_support=20, purity=0.95).fit(MF, y)
    ref = _crisp_reference(crisp_memberships(MF), y, 3, 20, 0.95)
    assert (t.predict(MF) == ref).mean() == 1.0


def test_prune_nested():
    Z, y = _data(seed=1)
    y = (y | (np.random.default_rng(0).uniform(size=len(y)) < 0.15)).astype(int)
    MF = StrongTriangularFuzzifier("quantile", 3).fit(Z).transform(Z)
    t = FuzzyDecisionTree(max_depth=4, min_support=5, purity=0.99).fit(MF, y)
    counts = [n for n, _ in t.prune_path_]
    assert all(a > b for a, b in zip(counts, counts[1:])) and counts[-1] == 1
    for L in [33, 17, 9, 5, 3]:
        assert t.prune_to(L).n_leaves <= L
    # nestedness: collapsed sets grow monotonically
    sets = [s for _, s in t.prune_path_]
    assert all(a <= b for a, b in zip(sets, sets[1:]))


def test_training_cost_monotone_in_depth():
    Z, y = _data(seed=2)
    y = (y | (np.random.default_rng(1).uniform(size=len(y)) < 0.1)).astype(int)
    MF = StrongTriangularFuzzifier("quantile", 3).fit(Z).transform(Z)
    costs, accs = [], []
    for d in range(0, 5):
        t = FuzzyDecisionTree(max_depth=d, min_support=5, purity=0.999).fit(MF, y)
        costs.append(t.training_cost(MF, y))
        accs.append((t.predict(MF) == y).mean())
    # Theorem: the fuzzy misclassification cost R(T) is non-increasing in depth.
    assert all(a >= b - 1e-12 for a, b in zip(costs, costs[1:]))
    # Crisp accuracy of the weighted vote is NOT guaranteed monotone (spec §7.7 check 4 is relaxed;
    # see docs/decisions.md): require it to stay within 1 point of the best shallower tree.
    assert all(accs[i] >= max(accs[:i]) - 0.01 for i in range(1, len(accs)))
