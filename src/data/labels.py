"""The ONLY sanctioned way to read labels.

Test labels are locked unless ``enable_test_access()`` is called. By design only
scripts/09_final_eval.py, scripts/10_leakage_audit.py, scripts/11_alignment.py and
scripts/12_make_paper_assets.py call it (statically enforced by tests/test_no_test_leak.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..utils.io import path

_TEST_ACCESS = {"enabled": False}
LOCKED = {"test", "expert"}


def enable_test_access(caller: str) -> None:
    _TEST_ACCESS["enabled"] = True
    log = path("results", "logs", "test_access.log")
    import datetime
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"{datetime.datetime.now().isoformat()} test labels opened by {caller}\n")


def get_labels(split: str, doc_ids=None) -> np.ndarray:
    if split in LOCKED and not _TEST_ACCESS["enabled"]:
        raise PermissionError(f"labels of '{split}' are locked; only scripts 09-12 may read them")
    lab = pd.read_parquet(path("data/processed", f"{split}_labels.parquet"))
    if doc_ids is None:
        return lab["label"].to_numpy()
    s = lab.set_index("doc_id")["label"]
    return s.loc[list(map(str, doc_ids))].to_numpy()
