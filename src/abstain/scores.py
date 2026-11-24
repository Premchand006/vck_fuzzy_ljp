"""M7 - abstention scores (spec §6.6), including R1 typed abstention."""
from __future__ import annotations

import numpy as np


def score_marg(mu: np.ndarray) -> np.ndarray:
    """S_marg = |mu_1 - mu_0|; mu is n x 2 (rows sum to 1)."""
    return np.abs(mu[:, 1] - mu[:, 0])


def score_maxprob(proba: np.ndarray) -> np.ndarray:
    return proba.max(1)


def conflict(F: np.ndarray, leaf_cls: np.ndarray, leaf_cf: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """kappa(x) = min(m0, m1) / (max(m0, m1) + eps), m_c = max_{l: c_l = c} tau_l CF_l."""
    act = F * leaf_cf[None, :]
    m = np.zeros((F.shape[0], 2))
    for c in (0, 1):
        sel = leaf_cls == c
        if sel.any():
            m[:, c] = act[:, sel].max(1)
    m = np.clip(m, 0, None)
    return m.min(1) / (m.max(1) + eps)


def n_eff(F: np.ndarray, leaf_N: np.ndarray) -> np.ndarray:
    return F @ leaf_N


def evidence(F: np.ndarray, leaf_N: np.ndarray, lam: float) -> np.ndarray:
    ne = n_eff(F, leaf_N)
    return ne / (ne + lam)


def score_typed(s_marg: np.ndarray, kappa: np.ndarray, nu: np.ndarray, a: float, b: float) -> np.ndarray:
    """S_typed = S_marg (1-kappa)^a nu^b ; (a, b) = (0, 0) reproduces S_marg exactly (0**0 == 1)."""
    return s_marg * np.power(1.0 - kappa, a) * np.power(nu, b)


def abstain_type(kappa: np.ndarray, nu: np.ndarray, k75: float, nu25: float) -> np.ndarray:
    t = np.full(len(kappa), "low-margin", dtype=object)
    low_ev = nu <= nu25
    t[low_ev] = "low-evidence"
    # conflict takes precedence; it requires rules of BOTH classes to fire (kappa > 0), otherwise a
    # dev quantile k75 = 0 (common when most cases fire one class only) would label everything conflict
    t[(kappa >= k75) & (kappa > 0)] = "conflict"
    return t


class TypedAbstainer:
    """Holds dev-fitted quantities (lambda, a, b, quantiles) for an FDT."""

    def __init__(self, a=0.0, b=0.0, lam=None, k75=None, nu25=None):
        self.a, self.b, self.lam, self.k75, self.nu25 = a, b, lam, k75, nu25

    def components(self, tree, MF):
        F = tree.firing(MF)
        mu = tree.predict_proba(MF, F)
        _, cls, cf, N = tree.leaf_table()
        kap = conflict(F, cls, cf)
        ne = n_eff(F, N)
        return mu, kap, ne

    def fit_dev(self, tree, MF_dev):
        mu, kap, ne = self.components(tree, MF_dev)
        if self.lam is None:
            self.lam = float(np.median(ne))
        nu = ne / (ne + self.lam)
        self.k75 = float(np.quantile(kap, 0.75))
        self.nu25 = float(np.quantile(nu, 0.25))
        return self

    def scores(self, tree, MF, a=None, b=None):
        a = self.a if a is None else a
        b = self.b if b is None else b
        mu, kap, ne = self.components(tree, MF)
        nu = ne / (ne + self.lam)
        sm = score_marg(mu)
        return {"mu": mu, "s_marg": sm, "kappa": kap, "nu": nu, "n_eff": ne,
                "s_typed": score_typed(sm, kap, nu, a, b),
                "type": abstain_type(kap, nu, self.k75, self.nu25)}
