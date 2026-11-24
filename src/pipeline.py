"""Shared helpers used by the numbered scripts."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np

from .data.features import concept_names, load_Z
from .fuzzy.sklearn_wrapper import FDTClassifier
from .utils.io import ROOT, cfg, load_json, path


def save_pickle(obj, p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "wb") as f:
        pickle.dump(obj, f)


def load_pickle(p: Path):
    with open(p, "rb") as f:
        return pickle.load(f)


def concept_data(split: str, variant: str = "full", tier: str = "tier1"):
    ids, Z, _ = load_Z(split, variant, tier)
    return ids, Z


def active_concepts() -> list[int]:
    """Concept indices kept after the dead-concept check of scripts/04 (all if not run)."""
    p = path("models", "active_concepts.json")
    if p.exists():
        return list(load_json(p)["active"])
    return list(range(len(concept_names())))


def main_fdt_config() -> dict:
    p = path("models", "fdt_main_config.json")
    if not p.exists():
        sys.exit("run scripts/05_train_fdt.py first (no dev-selected FDT config)")
    return load_json(p)


def make_fdt(conf: dict, **override) -> FDTClassifier:
    from .utils.weights import class_weight_mode
    c = {"class_weight": class_weight_mode(), **conf, **override}
    keys = FDTClassifier().get_params().keys()
    return FDTClassifier(**{k: v for k, v in c.items() if k in keys})


def predict_budget(model: FDTClassifier, X, L: int | None):
    """Probabilities of the FDT pruned to <= L leaves (restores the unpruned state)."""
    saved = set(model.tree_._collapsed)
    if L is not None:
        model.tree_.prune_to(L)
    P = model.predict_proba(X)
    n = model.tree_.n_leaves
    model.tree_.set_collapsed(saved)
    return P, n


def term_threshold(T: int) -> int:
    """index of the first term that is >= 'Medium' (T=2 -> High, T=3 -> Medium, T=5 -> Medium)."""
    return {1: 1, 2: 1, 3: 1, 4: 2, 5: 2}.get(T, T // 2)


def seed() -> int:
    return int(cfg()["seed"])


__all__ = ["ROOT", "save_pickle", "load_pickle", "concept_data", "concept_names", "main_fdt_config",
           "make_fdt", "predict_budget", "term_threshold", "seed", "np"]
