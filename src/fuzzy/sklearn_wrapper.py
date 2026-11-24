"""sklearn-compatible FDT on raw concept scores (fuzzifier + tree), used for grids and 5x2cv."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from .fdt import FuzzyDecisionTree
from .fuzzifier import StrongTriangularFuzzifier, crisp_memberships


class FDTClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, method="quantile", T=3, max_depth=4, min_support=20, purity=0.90,
                 min_gain=1e-4, criterion="gini", alpha=1.0, aggregation="vote", crisp=False,
                 leaf_budget=None, delta=1e-3, seed=0, features=None, class_weight=None):
        self.method, self.T, self.max_depth, self.min_support = method, T, max_depth, min_support
        self.purity, self.min_gain, self.criterion, self.alpha = purity, min_gain, criterion, alpha
        self.aggregation, self.crisp, self.leaf_budget = aggregation, crisp, leaf_budget
        self.delta, self.seed, self.features = delta, seed, features
        self.class_weight = class_weight

    def _cols(self, X):
        X = np.asarray(X, float)
        return X if self.features is None else X[:, list(self.features)]

    def _mf(self, X):
        MF = self.fuzzifier_.transform(self._cols(X))
        return crisp_memberships(MF) if self.crisp else MF

    def fit(self, X, y):
        Xc = self._cols(X)
        self.fuzzifier_ = StrongTriangularFuzzifier(self.method, self.T, self.delta, self.seed).fit(Xc)
        self.tree_ = FuzzyDecisionTree(self.max_depth, self.min_support, self.purity, self.min_gain,
                                       self.criterion, self.alpha, self.aggregation,
                                       class_weight=self.class_weight)
        self.tree_.fit(self._mf(X), np.asarray(y))
        if self.leaf_budget:
            self.tree_.prune_to(int(self.leaf_budget))
        self.classes_ = np.array([0, 1])
        return self

    def memberships(self, X):
        return self._mf(X)

    def predict_proba(self, X):
        return self.tree_.predict_proba(self._mf(X))

    def predict(self, X):
        return self.predict_proba(X).argmax(1)

    def complexity(self):
        return self.tree_.complexity()
