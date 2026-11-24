"""E5 explanation alignment on ILDC_expert (spec §6.9, exploratory, n = 56).

E_d: evidence sentences of conditions with term >= Medium in the top-3 fired rules of the main FDT.
X_d: union of sentences any expert marked. Match: token-F1 >= 0.5 (sensitivity: 0.4).
Comparators (each |E_d| sentences): random (1000 draws), last sentences, TF-IDF-LR top-weighted.
Writes results/alignment.csv (T7), results/alignment_docs.csv, results/hypotheses_11.csv (H7),
results/alignment_expert_fields.txt (U3: the observed expert-field structure).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.baselines.tfidf import top_weighted_sentences  # noqa: E402
from src.data.features import load_Z  # noqa: E402
from src.data.labels import enable_test_access  # noqa: E402
from src.data.preprocess import split_sentences  # noqa: E402
from src.eval.alignment import doc_metrics, expert_sentences, precision  # noqa: E402
from src.pipeline import concept_data, load_pickle, term_threshold  # noqa: E402
from src.utils.io import cfg, path, save_results  # noqa: E402


def main():
    enable_test_access("scripts/11_alignment.py")
    c = cfg()
    rng = np.random.default_rng(c["seed"])
    extra_p = path("data/processed", "expert_extra.parquet")
    if not extra_p.exists():
        sys.exit("no expert annotation columns found (data/processed/expert_extra.parquet); E5 is cut.")
    extra = pd.read_parquet(extra_p)
    ecols = [col for col in extra.columns if col != "doc_id"]
    with open(path("results", "alignment_expert_fields.txt"), "w", encoding="utf-8") as f:
        f.write(f"columns: {ecols}\n")
        for col in ecols:
            v = extra[col].iloc[0]
            f.write(f"--- {col}: type={type(v).__name__}\n{str(v)[:1500]}\n")

    pp = c["preprocess"]

    def splitter(s):
        # same min-token rule as document sentences: drops citation fragments such as "210."
        return [t for t, _ in split_sentences(s, pp["abbreviations"], pp["min_tokens"], 10_000)[0]]

    ids, Z = concept_data("expert")
    _, _, fdf = load_Z("expert")
    S = pd.read_parquet(path("data/processed", "expert_sentences.parquet"))
    fdt = load_pickle(path("models", "fdt_main.pkl"))
    feats = fdt.features if fdt.features is not None else list(range(Z.shape[1]))
    MF = fdt.memberships(Z)
    from src.concepts.inventory import load_concepts
    cids = [k.id for k in load_concepts()]
    vec = lr = None
    if path("models", "baselines", "B1.pkl").exists():
        vec = load_pickle(path("models", "baselines", "tfidf_vectorizer.pkl"))
        lr = load_pickle(path("models", "baselines", "B1.pkl"))
    extra = extra.set_index("doc_id")

    rows = []
    for i, d in enumerate(ids):
        sents = S[S["doc_id"] == d].sort_values("sent_id")
        stext = sents["text"].tolist()
        if d not in extra.index or not stext:
            continue
        X = expert_sentences(extra.loc[d], ecols, splitter)
        if not X:
            continue
        _, top = fdt.tree_.explain(MF, i, top=3)
        E_ids = []
        for rule, tau, _ in top:
            for p, t in rule.conditions:
                if t >= term_threshold(len(fdt.fuzzifier_.peaks_[p])):
                    sid = int(fdf.iloc[i][f"ev_{cids[feats[p]]}"])
                    if sid >= 0 and sid not in E_ids:
                        E_ids.append(sid)
        sid2text = dict(zip(sents["sent_id"], sents["text"]))
        E = [sid2text[s] for s in E_ids if s in sid2text]
        k = len(E)
        if k == 0:
            rows.append({"doc_id": d, "k": 0, "n_sents": len(stext), "n_expert": len(X)})
            continue
        r = {"doc_id": d, "k": k, "n_sents": len(stext), "n_expert": len(X)}
        for thr in (0.5, 0.4):
            tag = "" if thr == 0.5 else "_t04"
            r[f"fdt_prec{tag}"], r[f"fdt_hit{tag}"] = doc_metrics(E, X, thr)
            draws = [precision([stext[j] for j in rng.choice(len(stext), min(k, len(stext)), replace=False)], X, thr)
                     for _ in range(1000 if thr == 0.5 else 200)]
            r[f"random_prec{tag}"] = float(np.mean(draws))
            r[f"random_hit{tag}"] = float(np.mean([x > 0 for x in draws]))
            r[f"last_prec{tag}"], r[f"last_hit{tag}"] = doc_metrics(stext[-k:], X, thr)
            if vec is not None:
                tw = top_weighted_sentences(vec, lr, stext, k)
                r[f"tfidf_prec{tag}"], r[f"tfidf_hit{tag}"] = doc_metrics([stext[j] for j in tw], X, thr)
        r["random_expected_prec"] = min(1.0, len(X) / len(stext))
        rows.append(r)
    D = pd.DataFrame(rows)
    save_results(D, "alignment_docs")
    V = D[D["k"] > 0].reset_index(drop=True)
    out = []
    nb = 2000
    for meth in ("fdt", "random", "last", "tfidf"):
        for tag, thr in (("", 0.5), ("_t04", 0.4)):
            col = f"{meth}_prec{tag}"
            if col not in V:
                continue
            vals = V[col].to_numpy(float)
            hits = V[f"{meth}_hit{tag}"].to_numpy(float)
            bs = [vals[rng.integers(0, len(vals), len(vals))].mean() for _ in range(nb)]
            bh = [hits[rng.integers(0, len(hits), len(hits))].mean() for _ in range(nb)]
            out.append({"method": meth, "token_f1_thr": thr, "n_docs": len(V), "precision": vals.mean(),
                        "prec_ci_lo": np.percentile(bs, 2.5), "prec_ci_hi": np.percentile(bs, 97.5),
                        "hit_rate": hits.mean(), "hit_ci_lo": np.percentile(bh, 2.5), "hit_ci_hi": np.percentile(bh, 97.5)})
    save_results(pd.DataFrame(out), "alignment")
    # H7: FDT hit-rate > random and > last (document bootstrap on paired differences)
    H = []
    for comp in ("random", "last"):
        dlt = (V["fdt_hit"] - V[f"{comp}_hit"]).to_numpy(float)
        bs = np.array([dlt[rng.integers(0, len(dlt), len(dlt))].mean() for _ in range(10000)])
        H.append({"H": "H7" if comp == "random" else "H7b", "statement": f"hit(FDT) - hit({comp}) > 0",
                  "direction": "greater", "diff": dlt.mean(), "ci_lo": np.percentile(bs, 2.5),
                  "ci_hi": np.percentile(bs, 97.5), "p_test": float(np.mean(bs <= 0)), "n_docs": len(V)})
    save_results(pd.DataFrame(H), "hypotheses_11")
    print(pd.DataFrame(out).to_string(index=False))


if __name__ == "__main__":
    main()
