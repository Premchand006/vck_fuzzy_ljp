"""M4 Tier-1 concept scoring for all splits (resume-safe), then feature assembly and the
author spot-check sheet (results/concept_spotcheck.csv, column `relevant` to be filled by hand).

  python scripts/03_score_concepts.py                 # all splits
  python scripts/03_score_concepts.py --splits train --limit 300   # Day-3 pilot
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.concepts.inventory import load_concepts, validate  # noqa: E402
from src.concepts.score_tier1 import score_split, write_features  # noqa: E402
from src.data.features import doc_order  # noqa: E402
from src.utils.io import cfg, path, save_results  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402


def spotcheck(split="train", seed=0):
    concepts = load_concepts()
    names = [c.id for c in concepts]
    f = pd.read_parquet(path("features", f"concepts_tier1_{split}.parquet"))
    S = pd.read_parquet(path("data/processed", f"{split}_sentences.parquet")).set_index(["doc_id", "sent_id"])
    rng = np.random.default_rng(seed)
    rows = []
    for c in concepts:
        n = 20 if c.id in ("C03", "C04", "C05", "C06") else 10
        # sample among docs where the concept is at least moderately present, plus random ones
        top = f.sort_values(c.id, ascending=False).head(max(200, n * 5))
        pick = top.iloc[rng.choice(len(top), min(n, len(top)), replace=False)]
        for _, r in pick.iterrows():
            sid = int(r[f"ev_{c.id}"])
            text = S.loc[(r["doc_id"], sid), "text"] if sid >= 0 and (r["doc_id"], sid) in S.index else ""
            rows.append({"concept": c.id, "name": c.name, "doc_id": r["doc_id"], "z": round(r[c.id], 4),
                         "evidence": text, "relevant": ""})
    p = path("results", "concept_spotcheck.csv")
    if p.exists() and pd.read_csv(p)["relevant"].notna().any():
        print("spot-check sheet already has annotations; writing concept_spotcheck_new.csv instead")
        p = path("results", "concept_spotcheck_new.csv")
    pd.DataFrame(rows).to_csv(p, index=False)
    print("wrote", p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["train", "dev", "test", "expert"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--m-max", type=int, default=None)
    a = ap.parse_args()
    set_seed(cfg()["seed"])
    concepts = load_concepts()
    validate(concepts)
    names = [c.id for c in concepts]
    for s in a.splits:
        if not path("data/processed", f"{s}_sentences.parquet").exists():
            print("skip (no sentences):", s)
            continue
        score_split(s, a.m_max, a.limit)
        ids = doc_order(s)
        if a.limit:
            ids = ids[:a.limit]
        write_features(s, ids, len(names), names)
        z = pd.read_parquet(path("features", f"concepts_tier1_{s}.parquet"))[names].to_numpy()
        assert not np.isnan(z).any() and (z >= 0).all() and (z <= 1).all()
        print(f"[{s}] features ok: {z.shape}")
    if "train" in a.splits:
        spotcheck()


if __name__ == "__main__":
    main()
