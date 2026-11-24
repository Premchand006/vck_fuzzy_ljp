"""M5 - strong triangular (Ruspini) partitions, spec §6.3.

Memberships are computed by piecewise-linear interpolation between sorted peaks with
constant shoulders, which is exactly the triangular strong partition of §6.3 and gives
sum_t A_t(z) = 1 for every z.
"""
from __future__ import annotations

import json
import logging
from typing import Sequence

import numpy as np

log = logging.getLogger("fuzzifier")

LABELS = {
    1: ["Any"],
    2: ["Low", "High"],
    3: ["Low", "Medium", "High"],
    4: ["Low", "Medium-Low", "Medium-High", "High"],
    5: ["Very Low", "Low", "Medium", "High", "Very High"],
}


def memberships(z: np.ndarray, peaks: Sequence[float]) -> np.ndarray:
    """n x T membership matrix for 1-D scores z and sorted peaks."""
    z = np.clip(np.asarray(z, dtype=float), 0.0, 1.0)
    c = np.asarray(peaks, dtype=float)
    T = len(c)
    if T == 1:
        return np.ones((len(z), 1))
    out = np.empty((len(z), T))
    eye = np.eye(T)
    for t in range(T):
        out[:, t] = np.interp(z, c, eye[t])
    return out


def _fcm_1d(z: np.ndarray, T: int, m: float, seed: int):
    import skfuzzy as fuzz
    cntr, u, *_rest, fpc = fuzz.cluster.cmeans(z[None, :], c=T, m=m, error=1e-6, maxiter=1000, seed=seed)
    return np.sort(cntr[:, 0]), float(fpc)


def _peaks(z: np.ndarray, method: str, T: int, seed: int, fcm_m: float) -> tuple[np.ndarray, dict]:
    info: dict = {}
    if method == "quantile":
        p = 0.05 + 0.9 * np.arange(T) / (T - 1)
        c = np.quantile(z, p)
    elif method == "fcm":
        c, info["fpc"] = _fcm_1d(z, T, fcm_m, seed)
    elif method == "gmm":
        from sklearn.mixture import GaussianMixture
        g = GaussianMixture(n_components=T, random_state=seed, n_init=3).fit(z[:, None])
        c = np.sort(g.means_[:, 0])
    elif method == "kmeans":
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=T, init="k-means++", n_init=10, random_state=seed).fit(z[:, None])
        c = np.sort(km.cluster_centers_[:, 0])
    else:
        raise ValueError(method)
    return np.clip(np.sort(np.asarray(c, float)), 0.0, 1.0), info


def guard_peaks(c: np.ndarray, delta: float) -> tuple[np.ndarray, int]:
    """Merge peaks closer than delta (degeneracy guard). Returns (peaks, n_merges)."""
    kept = [c[0]]
    merges = 0
    for v in c[1:]:
        if v - kept[-1] < delta:
            merges += 1
        else:
            kept.append(v)
    return np.asarray(kept), merges


class StrongTriangularFuzzifier:
    def __init__(self, method: str = "quantile", T: int | str = 3, delta: float = 1e-3,
                 seed: int = 0, fcm_m: float = 2.0, T_range: tuple[int, int] = (2, 5)):
        self.method, self.T, self.delta, self.seed, self.fcm_m = method, T, delta, seed, fcm_m
        self.T_range = T_range
        self.peaks_: list[np.ndarray] = []
        self.merge_log_: list[dict] = []
        self.names_: list[str] = []

    # -- fitting ---------------------------------------------------------------------------
    def fit(self, Z: np.ndarray, names: Sequence[str] | None = None):
        Z = np.clip(np.asarray(Z, float), 0, 1)
        self.names_ = list(names) if names is not None else [f"z{k}" for k in range(Z.shape[1])]
        self.peaks_, self.merge_log_ = [], []
        for k in range(Z.shape[1]):
            z = Z[:, k]
            if self.T == "auto":  # FCM-FPC model selection (reused asset of the old project)
                best = None
                for T in range(self.T_range[0], self.T_range[1] + 1):
                    c, info = _peaks(z, "fcm", T, self.seed, self.fcm_m)
                    if best is None or info["fpc"] > best[1]:
                        best = (c, info["fpc"])
                c = best[0]
            else:
                c, _ = _peaks(z, self.method, int(self.T), self.seed, self.fcm_m)
            T0 = len(c)
            c, merges = guard_peaks(c, self.delta)
            if merges:
                rec = {"concept": self.names_[k], "T_requested": T0, "T_after": len(c), "merges": merges}
                self.merge_log_.append(rec)
                log.info("degeneracy merge: %s", rec)
            self.peaks_.append(c)
        return self

    @classmethod
    def from_peaks(cls, peaks: Sequence[Sequence[float]], names=None):
        f = cls(method="given", T=0)
        f.peaks_ = [np.asarray(p, float) for p in peaks]
        f.names_ = list(names) if names is not None else [f"z{k}" for k in range(len(peaks))]
        return f

    # -- use -------------------------------------------------------------------------------
    def transform(self, Z: np.ndarray) -> list[np.ndarray]:
        Z = np.asarray(Z, float)
        return [memberships(Z[:, k], self.peaks_[k]) for k in range(len(self.peaks_))]

    def term_labels(self, k: int) -> list[str]:
        return LABELS.get(len(self.peaks_[k]), [f"T{t}" for t in range(len(self.peaks_[k]))])

    @property
    def T_per_concept(self) -> list[int]:
        return [len(p) for p in self.peaks_]

    def to_json(self) -> str:
        return json.dumps({"method": self.method, "T": self.T, "delta": self.delta, "names": self.names_,
                           "peaks": [p.tolist() for p in self.peaks_], "merges": self.merge_log_}, indent=2)

    @classmethod
    def from_json(cls, s: str):
        d = json.loads(s)
        f = cls(method=d["method"], T=d["T"], delta=d["delta"])
        f.peaks_ = [np.asarray(p) for p in d["peaks"]]
        f.names_ = d["names"]
        f.merge_log_ = d.get("merges", [])
        return f

    def plot(self, k: int, ax=None, label=None):
        import matplotlib.pyplot as plt
        ax = ax or plt.gca()
        x = np.linspace(0, 1, 501)
        M = memberships(x, self.peaks_[k])
        for t, lab in enumerate(self.term_labels(k)):
            ax.plot(x, M[:, t], label=f"{label + ': ' if label else ''}{lab}")
        ax.set_title(self.names_[k])
        return ax


def crisp_memberships(MF: list[np.ndarray]) -> list[np.ndarray]:
    """One-hot argmax-term memberships (ablation A5: crisp multiway tree on identical partitions)."""
    out = []
    for M in MF:
        H = np.zeros_like(M)
        H[np.arange(len(M)), M.argmax(1)] = 1.0
        out.append(H)
    return out
