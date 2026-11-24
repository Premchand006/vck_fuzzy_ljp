"""Class weighting shared by every trained model (configs/base.yaml -> class_weight).
Weights come from TRAIN labels only: w_c = n / (K * n_c) ('balanced', as in scikit-learn)."""
from __future__ import annotations

import numpy as np

from .io import cfg


def class_weight_mode() -> str | None:
    return cfg().get("class_weight")


def class_weights(y, mode: str | None = "balanced") -> np.ndarray:
    """Per-class weights [w_0, w_1] (ones if mode is None)."""
    y = np.asarray(y).astype(int)
    if mode is None:
        return np.ones(2)
    if mode != "balanced":
        raise ValueError(f"unknown class_weight {mode!r}")
    n_c = np.bincount(y, minlength=2).astype(float)
    return np.where(n_c > 0, len(y) / (2 * np.maximum(n_c, 1)), 0.0)


def sample_weights(y, mode: str | None = "balanced") -> np.ndarray:
    y = np.asarray(y).astype(int)
    return class_weights(y, mode)[y]
