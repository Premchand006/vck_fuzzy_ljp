"""B10 (optional) - minimal first-order TSK ANFIS on the top-k concepts (k=4, 2 Gaussian MFs each,
2^4 = 16 rules), trained with Adam on binary cross-entropy. Neuro-fuzzy reference only."""
from __future__ import annotations

import itertools

import numpy as np


class ANFIS:
    def __init__(self, n_mfs=2, epochs=200, lr=0.01, seed=2026):
        self.n_mfs, self.epochs, self.lr, self.seed = n_mfs, epochs, lr, seed

    def _forward(self, X):
        torch = self._torch
        x = X[:, :, None]                                            # n x d x M
        mf = torch.exp(-0.5 * ((x - self.c) / (self.s.abs() + 1e-3)) ** 2)
        w = torch.ones(X.shape[0], len(self.rules_))
        for r, combo in enumerate(self.rules_):
            w[:, r] = torch.stack([mf[:, i, m] for i, m in enumerate(combo)], 1).prod(1)
        wn = w / (w.sum(1, keepdim=True) + 1e-12)
        f = X @ self.P.T + self.b                                    # n x R (first-order consequents)
        return (wn * f).sum(1)

    def fit(self, X, y):
        import torch
        self._torch = torch
        torch.manual_seed(self.seed)
        X = torch.tensor(np.asarray(X), dtype=torch.float32)
        y = torch.tensor(np.asarray(y), dtype=torch.float32)
        d = X.shape[1]
        self.rules_ = list(itertools.product(range(self.n_mfs), repeat=d))
        q = torch.tensor(np.quantile(X.numpy(), np.linspace(0.2, 0.8, self.n_mfs), axis=0).T, dtype=torch.float32)
        self.c = q.clone().requires_grad_(True)
        self.s = torch.full((d, self.n_mfs), 0.25).requires_grad_(True)
        self.P = torch.zeros(len(self.rules_), d, requires_grad=True)
        self.b = torch.zeros(len(self.rules_), requires_grad=True)
        opt = torch.optim.Adam([self.c, self.s, self.P, self.b], lr=self.lr)
        from ..utils.weights import class_weight_mode, sample_weights
        sw = torch.tensor(sample_weights(y.numpy().astype(int), class_weight_mode()), dtype=torch.float32)
        lossf = torch.nn.BCEWithLogitsLoss(weight=sw)
        for _ in range(self.epochs):
            opt.zero_grad()
            loss = lossf(self._forward(X), y)
            loss.backward()
            opt.step()
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        torch = self._torch
        with torch.no_grad():
            p = torch.sigmoid(self._forward(torch.tensor(np.asarray(X), dtype=torch.float32))).numpy()
        return np.c_[1 - p, p]

    def predict(self, X):
        return self.predict_proba(X).argmax(1)

    def complexity(self):
        return {"n_rules": len(self.rules_)}

    def __getstate__(self):
        d = self.__dict__.copy()
        d.pop("_torch", None)
        return d

    def __setstate__(self, d):
        import torch
        self.__dict__.update(d)
        self._torch = torch


class ColumnSelect:
    """Applies a model to a fixed subset of columns of the full concept matrix."""

    def __init__(self, model, cols):
        self.m, self.cols = model, list(cols)
        self.classes_ = np.array([0, 1])

    def predict_proba(self, X):
        return self.m.predict_proba(np.asarray(X)[:, self.cols])

    def predict(self, X):
        return self.predict_proba(X).argmax(1)

    def complexity(self):
        return self.m.complexity()
