import numpy as np
import pytest

from src.fuzzy.fuzzifier import StrongTriangularFuzzifier, guard_peaks, memberships


@pytest.mark.parametrize("method", ["quantile", "fcm", "gmm", "kmeans"])
@pytest.mark.parametrize("T", [2, 3, 5])
def test_fuzzifier_partition(method, T):
    rng = np.random.default_rng(0)
    Ztr = rng.beta(2, 3, size=(500, 3))
    f = StrongTriangularFuzzifier(method, T, seed=0).fit(Ztr)
    Z = rng.uniform(-0.1, 1.1, size=(10000, 3))
    for M in f.transform(Z):
        assert np.allclose(M.sum(1), 1.0, atol=1e-9)
        assert (M >= -1e-12).all() and (M <= 1 + 1e-12).all()


@pytest.mark.parametrize("method", ["quantile", "fcm", "gmm", "kmeans"])
def test_fuzzifier_monotone_peaks(method):
    rng = np.random.default_rng(1)
    Z = np.c_[rng.beta(2, 5, 400), np.r_[np.zeros(390), rng.uniform(0, 1, 10)]]  # 2nd ~ degenerate
    f = StrongTriangularFuzzifier(method, 3, seed=0).fit(Z)
    for c in f.peaks_:
        assert np.all(np.diff(c) >= 1e-3)


def test_degeneracy_merge_logged():
    Z = np.c_[np.zeros(100)]
    f = StrongTriangularFuzzifier("quantile", 3).fit(Z)
    assert len(f.peaks_[0]) == 1 and f.merge_log_


def test_triangle_shape():
    M = memberships(np.array([0.0, 0.2, 0.5, 0.75, 1.0]), [0.2, 0.5, 0.8])
    assert np.allclose(M[1], [1, 0, 0]) and np.allclose(M[2], [0, 1, 0])
    assert np.allclose(M[3], [0, 1 / 6, 5 / 6])
    assert np.allclose(M[0], [1, 0, 0]) and np.allclose(M[4], [0, 0, 1])


def test_guard():
    c, m = guard_peaks(np.array([0.1, 0.1005, 0.5]), 1e-3)
    assert m == 1 and len(c) == 2


def test_fcm_auto():
    rng = np.random.default_rng(2)
    Z = np.r_[rng.normal(0.1, 0.02, 200), rng.normal(0.9, 0.02, 200)].clip(0, 1)[:, None]
    f = StrongTriangularFuzzifier("fcm", "auto", seed=0).fit(Z)
    assert 2 <= len(f.peaks_[0]) <= 5
