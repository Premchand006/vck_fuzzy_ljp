"""Loading concept feature matrices (label-free)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..concepts.inventory import load_concepts
from ..utils.io import path


def concept_names() -> list[str]:
    return [c.id for c in load_concepts()]


def load_Z(split: str, variant: str = "full", tier: str = "tier1"):
    suffix = "" if variant == "full" else f"_{variant}"
    df = pd.read_parquet(path("features", f"concepts_{tier}{suffix}_{split}.parquet"))
    names = concept_names()
    return df["doc_id"].astype(str).to_numpy(), df[names].to_numpy(float), df


def load_texts(split: str):
    df = pd.read_parquet(path("data/processed", f"{split}_docs.parquet"))
    return df["doc_id"].astype(str).to_numpy(), df["text"].tolist()


def doc_order(split: str) -> np.ndarray:
    return pd.read_parquet(path("data/processed", f"{split}_docs.parquet"))["doc_id"].astype(str).to_numpy()
