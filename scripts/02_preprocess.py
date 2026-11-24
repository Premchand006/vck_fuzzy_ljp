"""M1 audit + M2 preprocessing: normalise, de-duplicate across splits, sentence-split.

Writes data/processed/{split}_docs.parquet, {split}_labels.parquet, {split}_sentences.parquet,
results/data_stats.csv (test/expert class balance is left blank: filled by 09_final_eval.py),
results/split_audit.csv and results/sentence_samples.txt (10 random docs for manual inspection).
"""
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data.load_iltur import load_raw  # noqa: E402
from src.data.preprocess import (ARTIFACT_COUNTS, build_word_freq, clean_text, sentences_frame,  # noqa: E402
                                 set_word_freq)
from src.utils.io import cfg, data_revision, is_smoke, path, save_results  # noqa: E402


def norm_hash(t: str) -> str:
    return hashlib.sha1(clean_text(t, fix_artifacts=False)[0].lower().encode()).hexdigest()


def main():
    c = cfg()
    pp = c["preprocess"]
    splits = list(c["dataset"]["splits"])
    raw = {s: load_raw(s) for s in splits if path("data/raw", f"{s}.parquet").exists()}
    if "train" not in raw:
        sys.exit("data/raw/train.parquet missing: run scripts/01_download.py")

    # ---- audit: overlaps and duplicates (label-free) -------------------------------------
    audit = []
    ids = {s: set(df["doc_id"]) for s, df in raw.items()}
    hashes = {s: df["text"].map(norm_hash) for s, df in raw.items()}
    for a in raw:
        for b in raw:
            if a < b:
                audit.append({"split_a": a, "split_b": b, "shared_ids": len(ids[a] & ids[b]),
                              "shared_texts": len(set(hashes[a]) & set(hashes[b]))})
    for s in raw:
        audit.append({"split_a": s, "split_b": s, "shared_ids": int(raw[s]["doc_id"].duplicated().sum()),
                      "shared_texts": int(hashes[s].duplicated().sum())})
    save_results(pd.DataFrame(audit), "split_audit")

    # IL-TUR `single_dev` (2,511) = original ILDC dev (994) + the WHOLE test set (1,517) (verified
    # 20 Nov 2026: 1,517 shared ids and texts). Selecting on it would tune on test, so every dev
    # document whose id or text is in test/expert is removed -> the original 994-document dev set.
    if "dev" in raw:
        locked_ids = set().union(*[ids[s] for s in ("test", "expert") if s in raw])
        locked_h = set().union(*[set(hashes[s]) for s in ("test", "expert") if s in raw])
        dv = raw["dev"]
        ddrop = dv["doc_id"].isin(locked_ids) | hashes["dev"].isin(locked_h)
        print(f"dropping {int(ddrop.sum())} dev docs that are test/expert documents "
              f"(dev {len(dv)} -> {int((~ddrop).sum())})")
        raw["dev"] = dv[~ddrop].reset_index(drop=True)
        hashes["dev"] = hashes["dev"][~ddrop].reset_index(drop=True)
        ids["dev"] = set(raw["dev"]["doc_id"])
        audit.append({"split_a": "dev(after removing test/expert)", "split_b": "test",
                      "shared_ids": len(ids["dev"] & ids.get("test", set())),
                      "shared_texts": len(set(hashes["dev"]) & set(hashes.get("test", [])))})
        save_results(pd.DataFrame(audit), "split_audit")

    # remove from train: any doc whose id or normalised text appears in dev/test/expert
    held = set().union(*[ids[s] for s in raw if s != "train"])
    held_h = set().union(*[set(hashes[s]) for s in raw if s != "train"])
    tr = raw["train"]
    drop = tr["doc_id"].isin(held) | hashes["train"].isin(held_h) | hashes["train"].duplicated()
    print(f"dropping {int(drop.sum())} train docs that overlap held-out splits or are duplicates")
    raw["train"] = tr[~drop].reset_index(drop=True)

    if is_smoke():
        sm = c["smoke"]
        rng = np.random.default_rng(c["seed"])
        for s in raw:
            n = sm.get(s, 100)
            if len(raw[s]) > n:
                raw[s] = raw[s].iloc[np.sort(rng.choice(len(raw[s]), n, replace=False))].reset_index(drop=True)

    # ILDC artefact reversal: word frequencies from the TRAIN split only (label-free)
    set_word_freq(build_word_freq(raw["train"]["text"]))
    stats, art = [], []
    for s, df in raw.items():
        before = dict(ARTIFACT_COUNTS)
        S, st = sentences_frame(df, pp["abbreviations"], pp["min_tokens"], pp["max_sentences"])
        df[["doc_id"]].assign(text=st.pop("clean_text").to_numpy()) \
            .to_parquet(path("data/processed", f"{s}_docs.parquet"), index=False)
        if "label" in df:
            df[["doc_id", "label"]].to_parquet(path("data/processed", f"{s}_labels.parquet"), index=False)
        extra = [col for col in df.columns if col not in ("doc_id", "text", "label")]
        if extra:
            df[["doc_id"] + extra].to_parquet(path("data/processed", f"{s}_extra.parquet"), index=False)
        S.to_parquet(path("data/processed", f"{s}_sentences.parquet"), index=False)
        st.to_parquet(path("data/processed", f"{s}_docstats.parquet"), index=False)
        pct = float(df["label"].mean() * 100) if ("label" in df and s in ("train", "dev")) else np.nan
        stats.append({"split": s, "n_docs": len(df), "pct_accepted": pct,
                      "mean_sents": st["n_sents"].mean(), "median_sents": st["n_sents"].median(),
                      "mean_words": st["n_words"].mean(), "pct_truncated": st["truncated"].mean() * 100,
                      "chars_removed_total": int(st["chars_removed"].sum()),
                      "data_revision_full": data_revision()})
        art.append({"split": s, **{k: ARTIFACT_COUNTS[k] - before[k] for k in ARTIFACT_COUNTS}})
        print(f"{s}: {len(df)} docs, {len(S)} sentences; artefact fixes {art[-1]}")
        if s == "train":
            rng = np.random.default_rng(0)
            with open(path("results", "sentence_samples.txt"), "w", encoding="utf-8") as f:
                for d in rng.choice(df["doc_id"].to_numpy(), min(10, len(df)), replace=False):
                    f.write(f"===== {d}\n")
                    for t in S[S["doc_id"] == d]["text"].head(40):
                        f.write("  | " + t + "\n")
    save_results(pd.DataFrame(stats), "data_stats")
    save_results(pd.DataFrame(art), "ildc_artifact_fixes")


if __name__ == "__main__":
    main()
