"""POST-HOC analyses P1-P8 (docs/decisions.md, "Post-hoc analysis plan", committed before this script
was first run). Reads test labels; never changes a model, a frozen config or a pre-registered result.
Every output is labelled post-hoc in the paper.

Outputs (results/):
  posthoc_neardup_docs.csv   P1 dev/test documents with a train near-duplicate (label-free detection)
  posthoc_dedup.csv          P1 every model on the full vs de-duplicated test set
  posthoc_dominance.csv      P2 single-concept and concept-group models
  posthoc_fuzzy_crisp.csv    P3 fuzzy vs crisp / vote vs winner (paired bootstrap)
  posthoc_h1_matched.csv     P4 H1 statistic on budgets where the FDT really has L leaves
  posthoc_cv.csv             P5 repeated CV and 5x2cv on train U dev
  posthoc_alignment.csv      P6 consensus / rank1 alignment (exploratory)
  posthoc_permutation.csv    P7 label-permutation null
  posthoc_bert.csv           P8 InLegalBERT diagnostics
  posthoc_bert_e6.csv        P9 InLegalBERT retrained with 6 epochs (only once features/inlegalbert_e6/ exists)
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import RepeatedStratifiedKFold  # noqa: E402

from src.abstain.selective import aurc, ece  # noqa: E402
from src.concepts.inventory import load_concepts  # noqa: E402
from src.data.features import load_texts, load_Z  # noqa: E402
from src.data.labels import enable_test_access, get_labels  # noqa: E402
from src.data.preprocess import split_sentences  # noqa: E402
from src.eval.alignment import expert_sentences, token_f1, _collect_strings  # noqa: E402
from src.eval.metrics import fast_macro_f1  # noqa: E402
from src.eval.stats import five_by_two_cv, mcnemar_exact, paired_bootstrap  # noqa: E402
from src.pipeline import (active_concepts, concept_data, load_pickle, main_fdt_config, make_fdt,  # noqa: E402
                          predict_budget, term_threshold)
from src.utils.io import cfg, load_json, load_yaml, path, save_results  # noqa: E402

DUP_THR = 0.9


def acc(y, p):
    return float(np.mean(np.asarray(y) == np.asarray(p)))


# ------------------------------------------------------------------------------------------ P1
def near_duplicates():
    ids_tr, t_tr = load_texts("train")
    vec = TfidfVectorizer(min_df=3, max_features=100_000, sublinear_tf=True).fit(t_tr)   # train text only
    A = vec.transform(t_tr)
    ytr = pd.Series(get_labels("train", ids_tr), index=list(map(str, ids_tr)))
    rows = []
    for split in ("dev", "test"):
        ids, txt = load_texts(split)
        Bm = vec.transform(txt)
        for s in range(0, Bm.shape[0], 300):
            S = (Bm[s:s + 300] @ A.T).tocsr()
            mx, am = S.max(1).toarray().ravel(), np.asarray(S.argmax(1)).ravel()
            for j in np.where(mx >= DUP_THR)[0]:
                rows.append({"split": split, "doc_id": str(ids[s + j]), "train_doc_id": str(ids_tr[am[j]]),
                             "cosine": float(mx[j])})
    D = pd.DataFrame(rows)
    for split in ("dev", "test"):
        m = D["split"] == split
        if m.any():
            y = get_labels(split, D.loc[m, "doc_id"].tolist())
            D.loc[m, "same_label_as_train"] = (y == ytr.loc[D.loc[m, "train_doc_id"]].to_numpy()).astype(int)
    save_results(D, "posthoc_neardup_docs")
    return set(D.loc[D["split"] == "test", "doc_id"])


def dedup_table(dups, P, yte, ids_te, B, seed):
    keep = ~np.isin(np.asarray(ids_te).astype(str), list(dups))
    models = [c[4:] for c in P.columns if c.startswith("p1::") and "MC-dropout" not in c]
    fdt = (P["p1::FDT (ours)"].to_numpy() > 0.5).astype(int)
    rows = []
    for m in models:
        yp = (P[f"p1::{m}"].to_numpy() > 0.5).astype(int)
        r = {"model": m, "acc_full": acc(yte, yp), "f1_full": fast_macro_f1(yte, yp),
             "acc_dedup": acc(yte[keep], yp[keep]), "f1_dedup": fast_macro_f1(yte[keep], yp[keep]),
             "acc_on_dups": acc(yte[~keep], yp[~keep]) if (~keep).any() else np.nan,
             "n_dedup": int(keep.sum()), "n_dups": int((~keep).sum())}
        if m != "FDT (ours)":
            r["mcnemar_p_vs_fdt_dedup"] = mcnemar_exact(yte[keep], fdt[keep], yp[keep])["p"]
            yk, fk, pk = yte[keep], fdt[keep], yp[keep]
            bs = paired_bootstrap(lambda i: acc(yk[i], pk[i]) - acc(yk[i], fk[i]), len(yk), B, seed)
            r.update({"dacc_vs_fdt_dedup": bs["diff"], "dacc_ci_lo": bs["ci_lo"], "dacc_ci_hi": bs["ci_hi"]})
        rows.append(r)
    save_results(pd.DataFrame(rows), "posthoc_dedup")


# ------------------------------------------------------------------------------------------ P2
def dominance(Ztr, ytr, Zdv, ydv, Zte, yte, fdt_pred):
    concepts = load_concepts()
    names = [k.id for k in concepts]
    groups = [k.group for k in concepts]
    feats = active_concepts()

    def lr(cols):
        m = LogisticRegression(class_weight="balanced", max_iter=5000).fit(Ztr[:, cols], ytr)
        return m.predict(Zdv[:, cols]), m.predict(Zte[:, cols])

    rows = []
    for k in feats:
        pd_, pt = lr([k])
        rows.append({"model": f"LogReg on {names[k]} only", "concepts": names[k], "group": groups[k],
                     "dev_acc": acc(ydv, pd_), "test_acc": acc(yte, pt), "test_f1": fast_macro_f1(yte, pt)})
    k13 = names.index("C13")
    sets = {"G1 only": [k for k in feats if groups[k] == "G1"], "G2 only": [k for k in feats if groups[k] == "G2"],
            "all but C13": [k for k in feats if k != k13], "all concepts": list(feats)}
    for nm, cols in sets.items():
        pd_, pt = lr(cols)
        rows.append({"model": f"LogReg on {nm}", "concepts": nm, "group": "set", "dev_acc": acc(ydv, pd_),
                     "test_acc": acc(yte, pt), "test_f1": fast_macro_f1(yte, pt)})
    grid = np.quantile(Ztr[:, k13], np.linspace(0.05, 0.95, 91))          # train quantiles, dev-chosen
    thr = max(grid, key=lambda t: fast_macro_f1(ydv, (Zdv[:, k13] > t).astype(int)))
    pt = (Zte[:, k13] > thr).astype(int)
    rows.append({"model": "C13 > dev threshold", "concepts": "C13", "group": "G2",
                 "dev_acc": acc(ydv, (Zdv[:, k13] > thr).astype(int)), "test_acc": acc(yte, pt),
                 "test_f1": fast_macro_f1(yte, pt), "agreement_with_fdt": acc(fdt_pred, pt), "threshold": float(thr)})
    save_results(pd.DataFrame(rows), "posthoc_dominance")


# ------------------------------------------------------------------------------------------ P3
def fuzzy_crisp(Zte, yte, ids_te, B, seed):
    def load(aid):
        m = load_pickle(path("models", "ablations", f"{aid}.pkl"))
        P = m.predict_proba(Zte)
        return np.abs(P[:, 1] - P[:, 0]), (P.argmax(1) == yte).astype(float)
    s_f, c_f = load("A1_quantile")          # same unpruned base as A5/A6, fuzzy, vote
    rows = []
    for aid, label in (("A5_crisp", "crisp (argmax terms) - fuzzy"), ("A6_winner", "single winner - vote")):
        s_x, c_x = load(aid)
        ra = paired_bootstrap(lambda i: aurc(s_x[i], c_x[i], ids_te[i]) - aurc(s_f[i], c_f[i], ids_te[i]), len(yte), B, seed)
        rc = paired_bootstrap(lambda i: c_x[i].mean() - c_f[i].mean(), len(yte), B, seed)
        rows.append({"comparison": label, "aurc_alt": aurc(s_x, c_x, ids_te), "aurc_fuzzy_vote": aurc(s_f, c_f, ids_te),
                     "d_aurc": ra["diff"], "d_aurc_ci_lo": ra["ci_lo"], "d_aurc_ci_hi": ra["ci_hi"],
                     "p_two_sided_aurc": ra["p_two_sided"], "d_acc": rc["diff"], "d_acc_ci_lo": rc["ci_lo"],
                     "d_acc_ci_hi": rc["ci_hi"], "n_distinct_scores_alt": int(len(np.unique(np.round(s_x, 9)))),
                     "n_distinct_scores_fuzzy": int(len(np.unique(np.round(s_f, 9))))})
    save_results(pd.DataFrame(rows), "posthoc_fuzzy_crisp")


# ------------------------------------------------------------------------------------------ P4
def h1_matched(Zte, yte, B, seed):
    g = load_yaml("fdt_grid.yaml")
    feats = active_concepts()
    fdt = load_pickle(path("models", "fdt_main.pkl"))
    sel = load_json(path("models", "fdt_main_config.json"))["selected_collapsed"]
    curves = {}
    for L in g["leaf_budgets"]:
        fdt.tree_.unprune()
        Pf, nl = predict_budget(fdt, Zte, L)
        fdt.tree_.set_collapsed(sel)
        cart = load_pickle(path("models", "baselines", f"E2_CART_L{L}.pkl"))
        if nl == L:
            curves[L] = (Pf.argmax(1), cart.predict(Zte[:, feats]))
    budgets = sorted(curves)
    r = paired_bootstrap(lambda i: np.mean([fast_macro_f1(yte[i], curves[L][0][i]) - fast_macro_f1(yte[i], curves[L][1][i])
                                            for L in budgets]), len(yte), B, seed)
    save_results(pd.DataFrame([{"budgets": ",".join(map(str, budgets)), **r}]), "posthoc_h1_matched")


# ------------------------------------------------------------------------------------------ P5
def cv_stability(Ztr, ytr, Zdv, ydv, seed):
    feats = active_concepts()
    X, y = np.r_[Ztr, Zdv][:, feats], np.r_[ytr, ydv]
    conf = {k: v for k, v in main_fdt_config().items() if k not in ("selected_collapsed", "selected_n_leaves")}
    fdt = make_fdt(conf, features=None)
    others = {nm: clone(load_pickle(path("models", "baselines", f"{b}.pkl")))
              for nm, b in (("Sparse LogReg", "B3"), ("CART", "B4"), ("Random Forest", "B5"))}
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=seed)
    acc_ = {k: [] for k in ["FDT", *others]}
    f1_ = {k: [] for k in acc_}
    for tr, te in cv.split(X, y):
        for k, est in [("FDT", fdt), *others.items()]:
            p = clone(est).fit(X[tr], y[tr]).predict(X[te])
            acc_[k].append(acc(y[te], p))
            f1_[k].append(fast_macro_f1(y[te], p))
    rows = []
    for k in acc_:
        r = {"model": k, "cv_acc_mean": np.mean(acc_[k]), "cv_acc_sd": np.std(acc_[k], ddof=1),
             "cv_f1_mean": np.mean(f1_[k]), "cv_f1_sd": np.std(f1_[k], ddof=1)}
        if k != "FDT":
            d = np.array(f1_["FDT"]) - np.array(f1_[k])
            r.update({"fdt_minus_model_f1_mean": d.mean(), "folds_fdt_better_f1": int((d > 0).sum()), "n_folds": len(d)})
            r.update({f"5x2cv_{kk}": v for kk, v in five_by_two_cv(fdt, others[k], X, y, seed, "f1_macro").items()})
        rows.append(r)
    save_results(pd.DataFrame(rows), "posthoc_cv")


# ------------------------------------------------------------------------------------------ P6
def alignment(seed, n_draws=1000):
    rng = np.random.default_rng(seed)
    pp = cfg()["preprocess"]

    def splitter(s):
        return [t for t, _ in split_sentences(s, pp["abbreviations"], pp["min_tokens"], 10_000)[0]]

    extra = pd.read_parquet(path("data/processed", "expert_extra.parquet")).set_index("doc_id")
    ecols = list(extra.columns)
    ids, Z = concept_data("expert")
    _, _, fdf = load_Z("expert")
    S = pd.read_parquet(path("data/processed", "expert_sentences.parquet"))
    fdt = load_pickle(path("models", "fdt_main.pkl"))
    feats = fdt.features if fdt.features is not None else list(range(Z.shape[1]))
    MF = fdt.memberships(Z)
    cids = [k.id for k in load_concepts()]
    rows = []
    for i, d in enumerate(ids):
        sents = S[S["doc_id"] == d].sort_values("sent_id")
        sid, stext = sents["sent_id"].tolist(), sents["text"].tolist()
        if d not in extra.index or not stext:
            continue
        row = extra.loc[d]
        # per-document-sentence salience: number of experts (any rank) and rank1 flag, token-F1 >= 0.5
        per_exp, rank1 = [], []
        for c in ecols:
            v = row[c]
            if not isinstance(v, dict):
                continue
            per_exp.append([x for s in _collect_strings({k: v[k] for k in v if str(k).startswith("rank")}) for x in splitter(s)])
            rank1.extend(x for s in _collect_strings(v.get("rank1")) for x in splitter(s))
        if not per_exp:
            continue
        n_exp = np.array([sum(any(token_f1(t, x) >= 0.5 for x in X) for X in per_exp) for t in stext])
        is_r1 = np.array([any(token_f1(t, x) >= 0.5 for x in rank1) for t in stext])
        _, top = fdt.tree_.explain(MF, i, top=3)
        E = []
        for rule, _, _ in top:
            for p, t in rule.conditions:
                if t >= term_threshold(len(fdt.fuzzifier_.peaks_[p])):
                    s_ = int(fdf.iloc[i][f"ev_{cids[feats[p]]}"])
                    if s_ in sid and sid.index(s_) not in E:
                        E.append(sid.index(s_))
        k = len(E)
        if k == 0:
            continue
        r = {"doc_id": d, "k": k, "n_sents": len(stext), "n_experts": len(per_exp)}
        for name, sal in (("any1", n_exp >= 1), ("consensus3", n_exp >= 3), ("rank1", is_r1)):
            draws = [sal[rng.choice(len(stext), k, replace=False)] for _ in range(n_draws)]
            r[f"{name}_base_rate"] = sal.mean()
            r[f"{name}_fdt_prec"] = sal[E].mean()
            r[f"{name}_fdt_hit"] = float(sal[E].any())
            r[f"{name}_random_prec"] = float(np.mean([x.mean() for x in draws]))
            r[f"{name}_random_hit"] = float(np.mean([x.any() for x in draws]))
            r[f"{name}_last_prec"] = sal[-k:].mean()
            r[f"{name}_last_hit"] = float(sal[-k:].any())
        rows.append(r)
    D = pd.DataFrame(rows)
    out = []
    for name in ("any1", "consensus3", "rank1"):
        for comp in ("random", "last"):
            for met in ("prec", "hit"):
                dl = (D[f"{name}_fdt_{met}"] - D[f"{name}_{comp}_{met}"]).to_numpy(float)
                bs = np.array([dl[rng.integers(0, len(dl), len(dl))].mean() for _ in range(10_000)])
                out.append({"salient_set": name, "metric": met, "comparator": comp, "n_docs": len(D),
                            "base_rate": D[f"{name}_base_rate"].mean(), "fdt": D[f"{name}_fdt_{met}"].mean(),
                            "comparator_value": D[f"{name}_{comp}_{met}"].mean(), "diff": dl.mean(),
                            "ci_lo": np.percentile(bs, 2.5), "ci_hi": np.percentile(bs, 97.5),
                            "p_greater": float(np.mean(bs <= 0))})
    save_results(pd.DataFrame(out), "posthoc_alignment")


# ------------------------------------------------------------------------------------------ P7
def permutation(Ztr, ytr, Zte, yte, seed, n=20):
    conf = {k: v for k, v in main_fdt_config().items() if k not in ("selected_collapsed", "selected_n_leaves")}
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(n):
        p = make_fdt(conf).fit(Ztr, rng.permutation(ytr)).predict(Zte)
        rows.append({"perm": r, "test_acc": acc(yte, p), "test_f1": fast_macro_f1(yte, p)})
    save_results(pd.DataFrame(rows), "posthoc_permutation")


# ------------------------------------------------------------------------------------------ P8
def bert_diag(P, yte, ids_dv, ydv):
    choice = load_json(path("models", "inlegalbert_choice.json"))
    rows = []
    for s in choice["seeds"]:
        meta = load_json(path("features", "inlegalbert", f"seed{s}_meta.json"))
        dt = pd.read_parquet(path("features", "inlegalbert", f"seed{s}_test.parquet")).set_index("doc_id")
        p1 = dt.loc[P["doc_id"].astype(str), "p1"].to_numpy()
        conf = np.maximum(p1, 1 - p1)
        correct = ((p1 > 0.5) == yte).astype(float)
        hist = meta["history"]
        rows.append({"seed": s, "median_seed": s == choice["median_seed"], "best_epoch": meta["best_epoch"],
                     "n_epochs": len(hist), "best_is_last_epoch": meta["best_epoch"] == len(hist),
                     "dev_f1_last_minus_prev": hist[-1]["dev_macro_f1"] - hist[-2]["dev_macro_f1"],
                     "test_acc": correct.mean(), "test_pred_accepted_rate": float((p1 > 0.5).mean()),
                     "test_true_accepted_rate": float(yte.mean()), "mean_confidence": conf.mean(),
                     "ece": ece(conf, correct, cfg()["abstention"]["ece_bins"])})
    save_results(pd.DataFrame(rows), "posthoc_bert")


# ------------------------------------------------------------------------------------------ P9
def e6_metas(tag="inlegalbert_e6"):
    """P9 inputs, or None if none were copied yet. A partial set (missing seed / not 6 epochs) is an error:
    P9 is never computed on a subset of seeds."""
    metas = sorted(path("features", tag, "x").parent.glob("seed*_meta.json"))
    if not metas:
        return None
    ms = sorted((load_json(p) for p in metas), key=lambda d: d["best_dev_macro_f1"])
    want = set(load_yaml("inlegalbert.yaml")["seeds"])
    bad = [m["seed"] for m in ms if len(m["history"]) != 6 or m.get("tag") != tag]
    missing = [f"seed{s}_{sp}" for s in sorted(want) for sp in ("dev", "test")
               if not path("features", tag, f"seed{s}_{sp}.parquet").exists()]
    if {m["seed"] for m in ms} != want or bad or missing:
        raise SystemExit(f"P9: incomplete outputs in features/{tag}/ (seeds found {sorted(m['seed'] for m in ms)}, "
                         f"expected {sorted(want)}; not 6 epochs: {bad}; missing files: {missing}). "
                         "Copy all three seeds from Drive first; P9 is never run on a partial set.")
    return ms


def bert_retrained(P, yte, ids_te, dups, B, seed, tag="inlegalbert_e6"):
    """Post-hoc 6-epoch InLegalBERT (docs/decisions.md, P9). Skipped until its outputs exist."""
    ms = e6_metas(tag)
    if ms is None:
        print(f"  P9 skipped: no features/{tag}/seed*_meta.json yet (run notebooks/colab_p9_inlegalbert_e6.ipynb)")
        return
    median_seed = ms[len(ms) // 2]["seed"]
    fdt = (P["p1::FDT (ours)"].to_numpy() > 0.5).astype(int)
    keep = ~np.isin(np.asarray(ids_te).astype(str), list(dups))
    rows = []
    for m in ms:
        dt = pd.read_parquet(path("features", tag, f"seed{m['seed']}_test.parquet")).set_index("doc_id")
        p1 = dt.loc[np.asarray(ids_te).astype(str), "p1"].to_numpy()
        yp = (p1 > 0.5).astype(int)
        conf = np.maximum(p1, 1 - p1)
        r = {"tag": tag, "seed": m["seed"], "median_seed": m["seed"] == median_seed, "best_epoch": m["best_epoch"],
             "n_epochs": len(m["history"]), "dev_macro_f1": m["best_dev_macro_f1"], "test_acc": acc(yte, yp),
             "test_f1": fast_macro_f1(yte, yp), "test_acc_dedup": acc(yte[keep], yp[keep]),
             "ece": ece(conf, (yp == yte).astype(float), cfg()["abstention"]["ece_bins"]),
             "pred_accepted_rate": float(yp.mean()), "mcnemar_p_vs_fdt": mcnemar_exact(yte, yp, fdt)["p"]}
        for name, msk in (("full", np.ones_like(keep)), ("dedup", keep)):
            yk, pk, fk = yte[msk], yp[msk], fdt[msk]
            bs = paired_bootstrap(lambda i: acc(yk[i], pk[i]) - acc(yk[i], fk[i]), len(yk), B, seed)
            r.update({f"dacc_vs_fdt_{name}": bs["diff"], f"dacc_ci_lo_{name}": bs["ci_lo"],
                      f"dacc_ci_hi_{name}": bs["ci_hi"]})
        rows.append(r)
    save_results(pd.DataFrame(rows), "posthoc_bert_e6")


def main():
    e6 = e6_metas()                      # fail fast on a partial P9 copy, before the long analyses run
    print("P9 inputs:", "none yet (P9 will be skipped)" if e6 is None else f"{len(e6)} seeds, complete")
    enable_test_access("scripts/13_posthoc.py")
    c = cfg()
    B, seed = c["stats"]["bootstrap_B"], c["seed"]
    ids_tr, Ztr = concept_data("train")
    ids_dv, Zdv = concept_data("dev")
    ids_te, Zte = concept_data("test")
    ytr, ydv, yte = get_labels("train", ids_tr), get_labels("dev", ids_dv), get_labels("test", ids_te)
    ids_te = np.asarray(ids_te)
    P = pd.read_parquet(path("results", "test_predictions.parquet"))
    assert (P["doc_id"].astype(str).to_numpy() == ids_te.astype(str)).all()
    fdt_pred = (P["p1::FDT (ours)"].to_numpy() > 0.5).astype(int)

    print("P1 near-duplicates");  dups = near_duplicates(); dedup_table(dups, P, yte, ids_te, B, seed)
    print("P2 dominance");        dominance(Ztr, ytr, Zdv, ydv, Zte, yte, fdt_pred)
    print("P3 fuzzy vs crisp");   fuzzy_crisp(Zte, yte, ids_te, B, seed)
    print("P4 matched H1");       h1_matched(Zte, yte, B, seed)
    print("P5 CV");               cv_stability(Ztr, ytr, Zdv, ydv, seed)
    print("P6 alignment");        alignment(seed)
    print("P7 permutation");      permutation(Ztr, ytr, Zte, yte, seed)
    print("P8 InLegalBERT");      bert_diag(P, yte, ids_dv, ydv)
    print("P9 InLegalBERT e6");   bert_retrained(P, yte, ids_te, dups, B, seed)


if __name__ == "__main__":
    main()
