"""M6 - multiway fuzzy decision tree (fuzzy ID3 family, Gini/entropy), spec §6.4-6.5.

Input to every method is MF: a list of K arrays, MF[k] of shape (n, T_k), rows summing to 1
(strong partition). Leaves are enumerated in DFS order of the *current* (possibly pruned) tree.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np


def _impurity(Nc: np.ndarray, criterion: str) -> float:
    N = Nc.sum()
    if N <= 0:
        return 0.0
    p = Nc / N
    if criterion == "gini":
        return float(1.0 - np.sum(p ** 2))
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


@dataclass
class Node:
    id: int
    depth: int
    path: tuple            # ((j, t), ...)
    Nc: np.ndarray         # fuzzy class mass, shape (2,)
    split: int | None = None
    children: list = field(default_factory=list)
    p: np.ndarray | None = None   # smoothed class distribution
    cls: int = 0
    cf: float = 0.0

    @property
    def N(self) -> float:
        return float(self.Nc.sum())

    def set_leaf_params(self, alpha: float):
        self.p = (self.Nc + alpha) / (self.N + 2 * alpha)
        self.cls = int(np.argmax(self.p))
        self.cf = float(2 * self.p[self.cls] - 1)


@dataclass
class Rule:
    leaf_index: int
    conditions: list       # [(concept_index, term_index)]
    cls: int
    cf: float
    support: float
    p: list

    def text(self, concept_names=None, term_labels=None, class_names=("REJECTED", "ACCEPTED")) -> str:
        if not self.conditions:
            ante = "TRUE"
        else:
            parts = []
            for j, t in self.conditions:
                cn = concept_names[j] if concept_names else f"z{j}"
                tl = term_labels[j][t] if term_labels else f"T{t}"
                parts.append(f"{cn} is {tl}")
            ante = " AND ".join(parts)
        return (f"IF {ante} THEN outcome is {class_names[self.cls]} "
                f"(CF={self.cf:.3f}, support={self.support:.1f})")


class FuzzyDecisionTree:
    def __init__(self, max_depth: int = 4, min_support: float = 20, purity: float = 0.90,
                 min_gain: float = 1e-4, criterion: str = "gini", alpha: float = 1.0,
                 aggregation: str = "vote", allowed_features: Sequence[int] | None = None,
                 class_weight: str | None = None):
        self.max_depth, self.min_support, self.purity = max_depth, min_support, purity
        self.class_weight = class_weight
        self.min_gain, self.criterion, self.alpha = min_gain, criterion, alpha
        self.aggregation = aggregation
        self.allowed_features = allowed_features

    # ------------------------------------------------------------------ fit
    def fit(self, MF: list[np.ndarray], y: np.ndarray):
        y = np.asarray(y).astype(int)
        self.K_ = len(MF)
        self.T_ = [M.shape[1] for M in MF]
        # Root membership = per-document class weight (1 when unweighted). Every class count N_v^c,
        # leaf CF and the pruning cost then use weighted memberships; with class_weight=None this is
        # exactly the unweighted tree.
        from ..utils.weights import sample_weights
        w0 = sample_weights(y, self.class_weight)
        self.N_total_ = float(w0.sum())
        self._next_id = 0
        self._nodes: dict[int, Node] = {}
        allowed = set(range(self.K_)) if self.allowed_features is None else set(self.allowed_features)
        self._candidates = sorted(j for j in allowed if self.T_[j] >= 2)
        self.root_ = self._grow(w0, set(), 0, (), MF, y)
        self._collapsed: set[int] = set()
        self._build_prune_path()
        return self

    def _new_node(self, depth, path, Nc) -> Node:
        node = Node(id=self._next_id, depth=depth, path=path, Nc=Nc)
        self._nodes[node.id] = node
        self._next_id += 1
        node.set_leaf_params(self.alpha)   # every node keeps leaf params (needed when pruned)
        return node

    def _grow(self, mu, used, depth, path, MF, y) -> Node:
        y1 = y == 1
        Nc = np.array([mu[~y1].sum(), mu[y1].sum()])
        node = self._new_node(depth, path, Nc)
        N = Nc.sum()
        if depth >= self.max_depth or N < self.min_support or N <= 0 or Nc.max() / N >= self.purity:
            return node
        parent_imp = _impurity(Nc, self.criterion)
        best_j, best_gain = None, self.min_gain
        for j in self._candidates:
            if j in used:
                continue
            cm = mu[:, None] * MF[j]                                   # n x T_j
            Ncj = np.stack([cm[~y1].sum(0), cm[y1].sum(0)])            # 2 x T_j
            child = sum(Ncj[:, t].sum() / N * _impurity(Ncj[:, t], self.criterion)
                        for t in range(Ncj.shape[1]))
            gain = parent_imp - child
            if gain > best_gain + 1e-15:
                best_j, best_gain = j, gain
        if best_j is None:
            return node
        node.split = best_j
        node.gain = best_gain
        node.children = [self._grow(mu * MF[best_j][:, t], used | {best_j}, depth + 1,
                                    path + ((best_j, t),), MF, y)
                         for t in range(MF[best_j].shape[1])]
        return node

    # ------------------------------------------------------------------ structure
    def _is_leaf(self, node: Node) -> bool:
        return not node.children or node.id in self._collapsed

    def leaves(self) -> list[Node]:
        out, stack = [], [self.root_]
        while stack:
            v = stack.pop()
            if self._is_leaf(v):
                out.append(v)
            else:
                stack.extend(reversed(v.children))
        return out

    def internal_nodes(self) -> list[Node]:
        out, stack = [], [self.root_]
        while stack:
            v = stack.pop()
            if not self._is_leaf(v):
                out.append(v)
                stack.extend(reversed(v.children))
        return out

    @property
    def n_leaves(self) -> int:
        return len(self.leaves())

    def _subtree_leaves(self, v: Node) -> list[Node]:
        if self._is_leaf(v):
            return [v]
        return [l for c in v.children for l in self._subtree_leaves(c)]

    # ------------------------------------------------------------------ pruning (weakest link)
    def _leaf_cost(self, v: Node) -> float:
        # R(leaf) = (1/N) sum_x tau(x) 1[c != y] = (N_v - N_v^{c_v}) / N
        return float(v.N - v.Nc[v.cls]) / self.N_total_

    def _build_prune_path(self):
        saved = set(self._collapsed)
        self._collapsed = set()
        seq = [(self.n_leaves, frozenset())]
        while True:
            internals = self.internal_nodes()
            if not internals:
                break
            best = None
            for v in internals:
                sub = self._subtree_leaves(v)
                g = (self._leaf_cost(v) - sum(self._leaf_cost(l) for l in sub)) / (len(sub) - 1)
                key = (round(g, 15), v.id)
                if best is None or key < best[0]:
                    best = (key, v)
            self._collapsed.add(best[1].id)
            seq.append((self.n_leaves, frozenset(self._collapsed)))
        self.prune_path_ = seq
        self._collapsed = saved

    def prune_to(self, L: int):
        """Largest subtree in the nested pruning sequence with <= L leaves (in place)."""
        for n_leaves, collapsed in self.prune_path_:
            if n_leaves <= L:
                self._collapsed = set(collapsed)
                return self
        self._collapsed = set(self.prune_path_[-1][1])
        return self

    def unprune(self):
        self._collapsed = set()
        return self

    def set_collapsed(self, collapsed):
        self._collapsed = set(collapsed)
        return self

    # ------------------------------------------------------------------ inference
    def firing(self, MF: list[np.ndarray]) -> np.ndarray:
        n = MF[0].shape[0]
        cols = []
        for leaf in self.leaves():
            f = np.ones(n)
            for j, t in leaf.path:
                f = f * MF[j][:, t]
            cols.append(f)
        return np.stack(cols, axis=1)

    def leaf_table(self):
        L = self.leaves()
        P = np.stack([l.p for l in L])
        cls = np.array([l.cls for l in L])
        cf = np.array([l.cf for l in L])
        N = np.array([l.N for l in L])
        return P, cls, cf, N

    def predict_proba(self, MF: list[np.ndarray], F: np.ndarray | None = None) -> np.ndarray:
        F = self.firing(MF) if F is None else F
        P, cls, cf, _ = self.leaf_table()
        if self.aggregation == "vote":
            return F @ P
        # single winner: class membership = p of the winning leaf
        w = F * cf[None, :]
        win = np.argmax(w, axis=1)
        return P[win]

    def predict(self, MF, F=None) -> np.ndarray:
        return self.predict_proba(MF, F).argmax(1)

    def training_cost(self, MF, y) -> float:
        """Fuzzy misclassification cost R(T) of the current tree."""
        F = self.firing(MF)
        _, cls, _, _ = self.leaf_table()
        wrong = (cls[None, :] != np.asarray(y)[:, None]).astype(float)
        return float((F * wrong).sum() / len(y))

    # ------------------------------------------------------------------ rules / explanations
    def rules(self) -> list[Rule]:
        return [Rule(i, list(l.path), l.cls, l.cf, l.N, l.p.tolist()) for i, l in enumerate(self.leaves())]

    def export_text(self, concept_names=None, term_labels=None) -> str:
        return "\n".join(f"R{i + 1}: " + r.text(concept_names, term_labels) for i, r in enumerate(self.rules()))

    def explain(self, MF, i: int, top: int = 3):
        """Top leaves for example i by tau * p(y_hat)."""
        F = self.firing([M[i:i + 1] for M in MF])[0]
        P, *_ = self.leaf_table()
        yhat = int((F @ P).argmax())
        score = F * P[:, yhat]
        order = np.argsort(-score)[:top]
        rules = self.rules()
        return yhat, [(rules[k], float(F[k]), float(score[k])) for k in order if F[k] > 0]

    def complexity(self) -> dict:
        L = self.leaves()
        lens = np.array([len(l.path) for l in L], float)
        N = np.array([l.N for l in L])
        conds = {c for l in L for c in l.path}
        return {"n_rules": len(L),
                "mean_rule_len": float(lens.mean()) if len(L) else 0.0,
                "wmean_rule_len": float((lens * N).sum() / max(N.sum(), 1e-12)),
                "n_concepts_used": len({j for j, _ in conds}),
                "n_conditions": len(conds),
                "depth": int(lens.max()) if len(L) else 0}

    def explanation_size(self, MF, thr: float = 0.1) -> float:
        return float((self.firing(MF) > thr).sum(1).mean())
