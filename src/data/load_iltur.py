"""M1 - IL-TUR / CJPE acquisition (Route B: raw parquet snapshot, no loading script).

Verified 2026-11-20: the dataset repo contains cjpe/{single_train,single_dev,test,expert,
multi_train,multi_dev}-*.parquet. Access is gated: accept the conditions on
https://huggingface.co/datasets/Exploration-Lab/IL-TUR with the account you are logged in as.
"""
from __future__ import annotations

import re

import pandas as pd

from ..utils.io import cfg, path

TEXT_CANDIDATES = ["text", "judgment", "document", "content"]
LABEL_CANDIDATES = ["label", "labels", "decision", "outcome"]
ID_CANDIDATES = ["id", "doc_id", "name", "case_id", "uid"]


def download(include_multi: bool = False) -> dict:
    from huggingface_hub import HfApi, hf_hub_download
    c = cfg()["dataset"]
    api = HfApi()
    info = api.dataset_info(c["repo_id"])
    revision = info.sha
    files = [s.rfilename for s in info.siblings if s.rfilename.startswith(c["subdir"] + "/")]
    out = {}
    wanted = dict(c["splits"])
    if include_multi:
        wanted["multi_train"] = "multi_train"
    for local, prefix in wanted.items():
        parts = sorted(f for f in files if re.match(rf"{c['subdir']}/{prefix}-\d+-of-\d+\.parquet$", f))
        if not parts:
            raise FileNotFoundError(f"no parquet for {prefix} in {c['repo_id']}")
        dfs = [pd.read_parquet(hf_hub_download(c["repo_id"], f, repo_type="dataset", revision=revision))
               for f in parts]
        df = pd.concat(dfs, ignore_index=True)
        df.to_parquet(path("data/raw", f"{local}.parquet"), index=False)
        out[local] = len(df)
        print(f"{local:8s} <- {prefix}: {len(df)} rows, columns={list(df.columns)}")
    path("data/raw", "REVISION").write_text(revision)
    return {"revision": revision, "sizes": out}


def _pick(cols, cands, what):
    low = {c.lower(): c for c in cols}
    for c in cands:
        if c in low:
            return low[c]
    raise KeyError(f"cannot find {what} column among {list(cols)}")


def normalise(df: pd.DataFrame) -> pd.DataFrame:
    """Return a frame with columns doc_id, text, label (+ any expert_* columns kept)."""
    tcol = _pick(df.columns, TEXT_CANDIDATES, "text")
    icol = _pick(df.columns, ID_CANDIDATES, "id") if any(
        c.lower() in ID_CANDIDATES for c in df.columns) else None
    lcol = None
    for c in LABEL_CANDIDATES:
        for col in df.columns:
            if col.lower() == c:
                lcol = col
    out = pd.DataFrame({"doc_id": df[icol].astype(str) if icol else df.index.astype(str),
                        "text": df[tcol].astype(str)})
    if lcol is not None:
        lm = cfg()["dataset"]["label_map"]
        out["label"] = df[lcol].map(lambda v: lm.get(str(v).upper(), lm.get(str(v), v))).astype(int)
    for col in df.columns:
        if col.lower().startswith("expert") or "rank" in col.lower():
            out[col] = df[col]
    return out


def load_raw(split: str) -> pd.DataFrame:
    return normalise(pd.read_parquet(path("data/raw", f"{split}.parquet")))
