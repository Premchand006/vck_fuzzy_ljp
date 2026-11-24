"""THE single test-set evaluation (spec §5.3 principle 4). Reads test labels.

Refuses to run unless (outside smoke mode):
  * docs/preregistration.md contains the line `STATUS: COMMITTED`,
  * configs/concepts.yaml matches docs/concepts.sha256 (frozen),
  * configs and the main FDT match docs/frozen_config.json (written by 08_dev_selection.py),
  * results/.test_run_done does not exist (use --force only with a logged reason).

Outputs (results/): main_results (T2), matched_complexity (T3), selective (T4), risk_curves (F4),
abstention_types (F5), ablations (T5), sensitivity, hypotheses_09, interpretability,
data_stats_test (T1 rows), test_predictions.parquet.
"""
import argparse
import datetime
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.abstain.scores import score_typed  # noqa: E402
from src.abstain.selective import aurc, acc_at_coverage, ece, eaurc, risk_curve  # noqa: E402
from src.baselines.concept_models import complexity_of  # noqa: E402
from src.concepts.inventory import is_frozen_and_intact  # noqa: E402
from src.data.features import load_texts  # noqa: E402
from src.data.labels import enable_test_access, get_labels  # noqa: E402
from src.eval.metrics import fast_macro_f1, predictive  # noqa: E402
from src.eval.stats import mcnemar_exact, paired_bootstrap  # noqa: E402
from src.pipeline import active_concepts, concept_data, load_pickle, predict_budget  # noqa: E402
from src.utils.io import ROOT, cfg, config_hash, file_sha256, is_smoke, load_json, load_yaml, path, save_results  # noqa: E402


def guard(force: str | None):
    lock = path("results", ".test_run_done")
    if is_smoke():
        print("[smoke] guards skipped")
        return lock
    prereg = ROOT / "docs" / "preregistration.md"
    # the status must be a line of its own (the instructions inside the file mention the phrase too)
    if not prereg.exists() or not re.search(r"(?m)^STATUS: COMMITTED\s*$", prereg.read_text(encoding="utf-8")):
        sys.exit("preregistration not committed: set 'STATUS: COMMITTED' in docs/preregistration.md "
                 "(and git-commit it) before the test run.")
    if not is_frozen_and_intact():
        sys.exit("concepts not frozen or changed since freeze: run `python run.py freeze-concepts`.")
    fr = load_json(path("docs", "frozen_config.json"))
    if fr["config_hash"] != config_hash():
        sys.exit("configs/*.yaml changed after 08_dev_selection.py froze them. Re-run 08 (dev only).")
    if fr["fdt_main_sha"] != file_sha256(path("models", "fdt_main.pkl")):
        sys.exit("models/fdt_main.pkl changed after freeze.")
    if lock.exists():
        if not force:
            sys.exit(f"test set already evaluated ({lock.read_text().strip()}). Use --force '<reason>' "
                     "only if a bug (not a result) forces a rerun; the reason is logged.")
        with open(path("results", "logs", "test_reruns.log"), "a", encoding="utf-8") as f:
            f.write(f"{datetime.datetime.now().isoformat()} RERUN reason: {force}\n")
    return lock


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", default=None, help="reason for re-running the test evaluation (logged)")
    args = ap.parse_args()
    lock = guard(args.force)
    enable_test_access("scripts/09_final_eval.py")
    c = cfg()
    B, seed = c["stats"]["bootstrap_B"], c["seed"]
    g = load_yaml("fdt_grid.yaml")
    feats = active_concepts()

    ids_dv, Zdv = concept_data("dev")
    ids_te, Zte = concept_data("test")
    ydv, yte = get_labels("dev", ids_dv), get_labels("test", ids_te)
    n = len(yte)

    # T1 rows for test / expert class balance
    t1 = [{"split": "test", "n_docs": n, "pct_accepted": yte.mean() * 100}]
    try:
        ids_ex, _ = concept_data("expert")
        t1.append({"split": "expert", "n_docs": len(ids_ex), "pct_accepted": get_labels("expert", ids_ex).mean() * 100})
    except Exception:  # noqa: BLE001
        pass
    save_results(pd.DataFrame(t1), "data_stats_test")

    # ------------------------------------------------------------------ collect predictions
    P_te, P_dv, info = {}, {}, {}
    fdt = load_pickle(path("models", "fdt_main.pkl"))
    ab = load_pickle(path("models", "abstainer.pkl"))
    P_te["FDT (ours)"], P_dv["FDT (ours)"] = fdt.predict_proba(Zte), fdt.predict_proba(Zdv)
    info["FDT (ours)"] = ("concepts", fdt.tree_.n_leaves, "rules")
    names = {"B0": "Majority", "B1": "TF-IDF + LogReg", "B2": "TF-IDF + LinearSVM", "B3": "Sparse LogReg",
             "B4": "CART", "B5": "Random Forest", "B6": "HistGradBoost", "B7": "fuzzytree (soft FDT)",
             "B8": "Keyword-FDT", "B10": "ANFIS (top-4)"}
    texts_te = texts_dv = Tte = Tdv = None
    for bid, nm in names.items():
        p = path("models", "baselines", f"{bid}.pkl")
        if not p.exists():
            continue
        m = load_pickle(p)
        if bid in ("B1", "B2"):
            if Tte is None:
                vec = load_pickle(path("models", "baselines", "tfidf_vectorizer.pkl"))
                texts_te, texts_dv = load_texts("test")[1], load_texts("dev")[1]
                Tte, Tdv = vec.transform(texts_te), vec.transform(texts_dv)
            Xt, Xd, inp = Tte, Tdv, "text"
        elif bid == "B8":
            kw = load_pickle(path("models", "baselines", "B8_keywords.pkl"))
            Xt, Xd, inp = kw.transform(load_texts("test")[1]), kw.transform(load_texts("dev")[1]), "keywords"
        else:
            Xt, Xd, inp = Zte[:, feats], Zdv[:, feats], "concepts"
        if bid == "B0":
            inp = "-"
        P_te[nm], P_dv[nm] = m.predict_proba(Xt), m.predict_proba(Xd)
        cx = complexity_of(m)
        info[nm] = (inp, cx.get("n_rules", cx.get("n_params", np.nan)), cx.get("kind", "rules"))
    # InLegalBERT
    bert_rows = []
    choice_p = path("models", "inlegalbert_choice.json")
    if choice_p.exists():
        choice = load_json(choice_p)
        for s in choice["seeds"]:
            dt = pd.read_parquet(path("features", "inlegalbert", f"seed{s}_test.parquet")).set_index("doc_id").loc[ids_te]
            bert_rows.append(predictive(yte, dt[["p0", "p1"]].to_numpy().argmax(1)) | {"seed": s})
        ms = choice["median_seed"]
        dt = pd.read_parquet(path("features", "inlegalbert", f"seed{ms}_test.parquet")).set_index("doc_id").loc[ids_te]
        dd = pd.read_parquet(path("features", "inlegalbert", f"seed{ms}_dev.parquet")).set_index("doc_id").loc[ids_dv]
        P_te["InLegalBERT"], P_dv["InLegalBERT"] = dt[["p0", "p1"]].to_numpy(), dd[["p0", "p1"]].to_numpy()
        info["InLegalBERT"] = ("last 512 tokens", 110_000_000, "params (approx.)")
        if "p1_mc_mean" in dt:
            P_te["InLegalBERT MC-dropout"] = np.c_[1 - dt["p1_mc_mean"], dt["p1_mc_mean"]]
            P_dv["InLegalBERT MC-dropout"] = np.c_[1 - dd["p1_mc_mean"], dd["p1_mc_mean"]]
        save_results(pd.DataFrame(bert_rows), "inlegalbert_seeds_test")

    pred = {k: v.argmax(1) for k, v in P_te.items()}
    fdt_pred = pred["FDT (ours)"]

    # ------------------------------------------------------------------ T2 main results
    rows = []
    for k, P in P_te.items():
        if k == "InLegalBERT MC-dropout":
            continue
        r = {"model": k, "input": info[k][0], **predictive(yte, pred[k]), "complexity": info[k][1],
             "complexity_kind": info[k][2]}
        r["mcnemar_p_vs_fdt"] = np.nan if k == "FDT (ours)" else mcnemar_exact(yte, fdt_pred, pred[k])["p"]
        if k == "InLegalBERT" and bert_rows:
            accs = [b_["acc"] for b_ in bert_rows]
            f1s = [b_["macro_f1"] for b_ in bert_rows]
            r.update({"acc_mean_seeds": np.mean(accs), "acc_std_seeds": np.std(accs),
                      "f1_mean_seeds": np.mean(f1s), "f1_std_seeds": np.std(f1s)})
        rows.append(r)
    save_results(pd.DataFrame(rows), "main_results")

    # ------------------------------------------------------------------ T3 matched complexity
    mrows, curves = [], {}
    for L in g["leaf_budgets"]:
        fdt.tree_.unprune()
        Pf, nl = predict_budget(fdt, Zte, L)
        fdt.tree_.set_collapsed(load_json(path("models", "fdt_main_config.json"))["selected_collapsed"])
        r = {"budget": L, "fdt_leaves": nl, "fdt_acc": (Pf.argmax(1) == yte).mean(),
             "fdt_f1": fast_macro_f1(yte, Pf.argmax(1))}
        curves[("FDT", L)] = Pf.argmax(1)
        p = path("models", "baselines", f"E2_CART_L{L}.pkl")
        if p.exists():
            m = load_pickle(p)
            yc = m.predict(Zte[:, feats])
            curves[("CART", L)] = yc
            r.update({"cart_leaves": m.get_n_leaves(), "cart_acc": (yc == yte).mean(), "cart_f1": fast_macro_f1(yte, yc),
                      "mcnemar_p_fdt_vs_cart": mcnemar_exact(yte, Pf.argmax(1), yc)["p"]})
        mrows.append(r)
    for k in load_yaml("baselines.yaml")["logreg_concepts"]["nnz_budgets"]:
        p = path("models", "baselines", f"E2_LR_k{k}.pkl")
        if p.exists():
            m = load_pickle(p)
            yl = m.predict(Zte[:, feats])
            mrows.append({"budget": f"nnz<={k}", "lr_nnz": int(np.sum(np.abs(m.coef_) > 1e-10)),
                          "lr_acc": (yl == yte).mean(), "lr_f1": fast_macro_f1(yte, yl)})
    save_results(pd.DataFrame(mrows), "matched_complexity")
    fdt.tree_.set_collapsed(load_json(path("models", "fdt_main_config.json"))["selected_collapsed"])

    # ------------------------------------------------------------------ T4 selective prediction
    MFte, MFdv = fdt.memberships(Zte), fdt.memberships(Zdv)
    s_te, s_dv = ab.scores(fdt.tree_, MFte), ab.scores(fdt.tree_, MFdv)
    scores = {"FDT (ours) | S_marg": (s_dv["s_marg"], s_te["s_marg"], P_te["FDT (ours)"]),
              "FDT (ours) | S_typed": (s_dv["s_typed"], s_te["s_typed"], P_te["FDT (ours)"])}
    for k in ["Sparse LogReg", "CART", "Random Forest", "HistGradBoost", "fuzzytree (soft FDT)", "InLegalBERT",
              "InLegalBERT MC-dropout"]:
        if k in P_te:
            scores[f"{k} | max prob"] = (P_dv[k].max(1), P_te[k].max(1), P_te[k])
    srows, rc = [], []
    covs = c["abstention"]["coverages"]
    for name, (sd, st, P) in scores.items():
        correct = (P.argmax(1) == yte).astype(float)
        r = {"model_score": name, "aurc": aurc(st, correct, ids_te), "eaurc": eaurc(st, correct, ids_te),
             "ece": ece(P.max(1), correct, c["abstention"]["ece_bins"])}
        for cv in covs:
            acc, real = acc_at_coverage(sd, st, correct, cv)
            r[f"acc@{int(cv * 100)}"] = acc
            r[f"realised_cov@{int(cv * 100)}"] = real
        srows.append(r)
        curve = risk_curve(st, correct, ids_te)
        for i in np.unique(np.linspace(0, n - 1, 200).astype(int)):
            rc.append({"model_score": name, "coverage": (i + 1) / n, "risk": curve[i]})
    save_results(pd.DataFrame(srows), "selective")
    save_results(pd.DataFrame(rc), "risk_curves")

    # F5 abstention types at 80% coverage
    thr = np.quantile(s_dv["s_typed"], 1 - c["abstention"]["type_coverage"])
    abst = s_te["s_typed"] < thr
    correct_fdt = (fdt_pred == yte)
    trows = []
    for t in ["conflict", "low-evidence", "low-margin"]:
        m = abst & (s_te["type"] == t)
        trows.append({"type": t, "n": int(m.sum()), "share_of_abstained": m.sum() / max(abst.sum(), 1),
                      "error_rate_if_predicted": 1 - correct_fdt[m].mean() if m.any() else np.nan})
    trows.append({"type": "predicted (not abstained)", "n": int((~abst).sum()), "share_of_abstained": np.nan,
                  "error_rate_if_predicted": 1 - correct_fdt[~abst].mean()})
    save_results(pd.DataFrame(trows), "abstention_types")

    # ------------------------------------------------------------------ T5 ablations + sensitivity
    reg = load_json(path("models", "ablations", "registry.json"))
    arows = []
    zcache = {"full": (Zte, Zdv)}
    for e in reg:
        v = e["variant"]
        if v not in zcache:
            zcache[v] = (concept_data("test", v)[1], concept_data("dev", v)[1])
        Zt, _ = zcache[v]
        m = load_pickle(path("models", "ablations", e["pkl"]))
        P = m.predict_proba(Zt)
        correct = (P.argmax(1) == yte).astype(float)
        arows.append({"id": e["id"], "factor": e["factor"], "level": e["level"], "acc": correct.mean(),
                      "macro_f1": fast_macro_f1(yte, P.argmax(1)), "n_rules": m.tree_.n_leaves,
                      "aurc_marg": aurc(np.abs(P[:, 1] - P[:, 0]), correct, ids_te)})
    correct = correct_fdt.astype(float)
    for a_, b_ in g["ablations"]["A7_ab"] + [[ab.a, ab.b]]:
        st = score_typed(s_te["s_marg"], s_te["kappa"], s_te["nu"], a_, b_)
        lev = f"(a,b)=({a_},{b_})" + (" dev-best" if [a_, b_] == [ab.a, ab.b] else "")
        arows.append({"id": f"A7_{a_}_{b_}", "factor": "A7 abstention components", "level": lev,
                      "acc": correct.mean(), "macro_f1": fast_macro_f1(yte, fdt_pred),
                      "n_rules": fdt.tree_.n_leaves, "aurc_marg": np.nan, "aurc_typed": aurc(st, correct, ids_te)})
    for mult in g["sensitivity"]["lambda_mult"]:
        ne = s_te["n_eff"]
        nu = ne / (ne + ab.lam * mult)
        st = score_typed(s_te["s_marg"], s_te["kappa"], nu, ab.a, ab.b)
        arows.append({"id": f"S_lambda{mult}", "factor": "sensitivity lambda", "level": f"x{mult}",
                      "acc": correct.mean(), "macro_f1": fast_macro_f1(yte, fdt_pred), "n_rules": fdt.tree_.n_leaves,
                      "aurc_typed": aurc(st, correct, ids_te)})
    save_results(pd.DataFrame(arows), "ablations")

    # ------------------------------------------------------------------ hypotheses H1-H5
    # Each row: d = A - B, its bootstrap CI, and p_test = the one-sided p-value for the
    # pre-registered direction (see docs/preregistration.md). Holm correction over H1-H7 and
    # the "supported" verdict are computed in 12_make_paper_assets.py.
    H = []
    budgets = [L for L in g["leaf_budgets"] if ("CART", L) in curves]
    if budgets:
        def h1(idx):
            return np.mean([fast_macro_f1(yte[idx], curves[("FDT", L)][idx]) -
                            fast_macro_f1(yte[idx], curves[("CART", L)][idx]) for L in budgets])
        r = paired_bootstrap(h1, n, B, seed)
        H.append({"H": "H1", "statement": "FDT macro-F1 > CART macro-F1 at matched leaves (mean over budgets)",
                  "direction": "greater", **r, "p_test": r["p_greater"]})
    if "Random Forest" in pred:
        yr = pred["Random Forest"]
        r = paired_bootstrap(lambda i: (fdt_pred[i] == yte[i]).mean() - (yr[i] == yte[i]).mean(), n, B, seed,
                             margin=-0.05)
        H.append({"H": "H2", "statement": "Acc(FDT) - Acc(RF) > -0.05 with <= 32 rules",
                  "direction": "greater", **r, "p_test": r["p_greater"], "fdt_rules": fdt.tree_.n_leaves,
                  "rule_condition_met": fdt.tree_.n_leaves <= 32})
    cf = correct_fdt.astype(float)

    def aurc_diff(sa, sb, ca, cb):
        return lambda i: aurc(sa[i], ca[i], ids_te[i]) - aurc(sb[i], cb[i], ids_te[i])
    r = paired_bootstrap(aurc_diff(s_te["s_typed"], s_te["s_marg"], cf, cf), n, B, seed)
    H.append({"H": "H3", "statement": "AURC(S_typed) - AURC(S_marg) < 0", "direction": "less", **r,
              "p_test": r["p_less"]})
    if "Sparse LogReg" in P_te:
        Pl = P_te["Sparse LogReg"]
        cl = (Pl.argmax(1) == yte).astype(float)
        r = paired_bootstrap(aurc_diff(s_te["s_typed"], Pl.max(1), cf, cl), n, B, seed)
        H.append({"H": "H4", "statement": "AURC(FDT,S_typed) - AURC(LogReg-on-concepts) < 0",
                  "direction": "less", **r, "p_test": r["p_less"]})
    if "InLegalBERT" in pred:
        yb = pred["InLegalBERT"]
        r = paired_bootstrap(lambda i: (yb[i] == yte[i]).mean() - (fdt_pred[i] == yte[i]).mean(), n, B, seed)
        mc = mcnemar_exact(yte, yb, fdt_pred)
        H.append({"H": "H5", "statement": "Acc(InLegalBERT) - Acc(FDT) > 0 (exact McNemar)",
                  "direction": "greater", **r, "mcnemar_p": mc["p"],
                  "p_test": mc["p"] if r["diff"] > 0 else 1.0})
    save_results(pd.DataFrame(H), "hypotheses_09")

    # ------------------------------------------------------------------ interpretability + fidelity
    cx = fdt.tree_.complexity()
    cx["explanation_size_tau>0.1"] = fdt.tree_.explanation_size(MFte, 0.1)
    if "InLegalBERT" in pred:
        cx["fidelity_to_inlegalbert"] = float((pred["InLegalBERT"] == fdt_pred).mean())
    for k in ("CART", "Sparse LogReg"):
        if k in info:
            cx[f"{k}_complexity"] = info[k][1]
    save_results(pd.DataFrame([cx]), "interpretability")

    # predictions for qualitative examples (E7)
    out = pd.DataFrame({"doc_id": ids_te, "y": yte})
    for k, P in P_te.items():
        out[f"p1::{k}"] = P[:, 1]
    out["s_marg"], out["s_typed"], out["kappa"], out["nu"], out["abst_type"] = (
        s_te["s_marg"], s_te["s_typed"], s_te["kappa"], s_te["nu"], s_te["type"])
    out["abstained@80"] = abst
    out.to_parquet(path("results", "test_predictions.parquet"), index=False)
    lock.write_text(datetime.datetime.now().isoformat(timespec="seconds"))
    print("final evaluation done; lock written:", lock)


if __name__ == "__main__":
    main()
