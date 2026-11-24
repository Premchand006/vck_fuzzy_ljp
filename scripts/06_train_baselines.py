"""M8 baselines B0-B8, B10 with dev selection (spec §9-10) + matched-complexity models (E2).

Every model is fit on train and selected on dev macro-F1 (ties -> lower complexity), then saved to
models/baselines/<ID>.pkl. Writes results/dev_baselines.csv, results/dev_grid_<ID>.csv.
  --skip-tfidf   skip B1/B2 (slow on CPU with 200k bigram features)
"""
import argparse
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.feature_selection import mutual_info_classif  # noqa: E402

from src.baselines import concept_models as cm  # noqa: E402
from src.baselines.anfis import ANFIS, ColumnSelect  # noqa: E402
from src.baselines.keyword_fdt import KeywordFeatures  # noqa: E402
from src.baselines.tfidf import fit_select, make_vectorizer  # noqa: E402
from src.data.features import load_texts  # noqa: E402
from src.data.labels import get_labels  # noqa: E402
from src.eval.metrics import predictive  # noqa: E402
from src.pipeline import active_concepts, concept_data, make_fdt, save_pickle  # noqa: E402
from src.utils.io import cfg, load_yaml, path, save_results  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402
from src.utils.weights import class_weight_mode, sample_weights  # noqa: E402


def logspace(spec):
    a, b, n = spec["logspace"]
    return list(np.logspace(a, b, n))


def record(rows, bid, name, inp, model, Xdv, ydv, params, extra=None):
    P = model.predict_proba(Xdv)
    rows.append({"id": bid, "model": name, "input": inp, **predictive(ydv, P.argmax(1)),
                 **{f"cx_{k}": v for k, v in cm.complexity_of(model).items()},
                 "params": str(params), **(extra or {})})
    save_pickle(model, path("models", "baselines", f"{bid}.pkl"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-tfidf", action="store_true")
    ap.add_argument("--skip-anfis", action="store_true")
    a = ap.parse_args()
    c, b = cfg(), load_yaml("baselines.yaml")
    seed = c["seed"]
    set_seed(seed)
    feats = active_concepts()
    ids_tr, Ztr = concept_data("train")
    ids_dv, Zdv = concept_data("dev")
    ytr, ydv = get_labels("train", ids_tr), get_labels("dev", ids_dv)
    Xtr, Xdv = Ztr[:, feats], Zdv[:, feats]
    rows = []

    # B0 majority
    record(rows, "B0", "Majority", "-", cm.make_majority().fit(Xtr, ytr), Xdv, ydv, {})

    # B3-B6 concept models
    grids = {
        "B3": ("Sparse LogReg", cm.make_logreg, {"C": logspace(b["logreg_concepts"]["C"]),
                                                 "penalty": b["logreg_concepts"]["penalty"]}),
        "B4": ("CART", cm.make_cart, {"max_depth": b["cart"]["max_depth"],
                                      "min_samples_leaf": b["cart"]["min_samples_leaf"]}),
        "B5": ("Random Forest", cm.make_rf, {"max_features": b["rf"]["max_features"],
                                             "min_samples_leaf": b["rf"]["min_samples_leaf"],
                                             "n_estimators": [b["rf"]["n_estimators"]]}),
        "B6": ("HistGradBoost", cm.make_hgb, {"learning_rate": b["hgb"]["learning_rate"],
                                              "max_depth": b["hgb"]["max_depth"], "max_iter": [b["hgb"]["max_iter"]]}),
    }
    for bid, (name, make, grid) in grids.items():
        m, params, table = cm.select_on_dev(make, grid, Xtr, ytr, Xdv, ydv, seed)
        save_results(pd.DataFrame(table), f"dev_grid_{bid}")
        record(rows, bid, name, "concepts", m, Xdv, ydv, params)
        print(bid, name, params)

    # B7 fuzzytree (soft binary-split fuzzy tree)
    from fuzzytree import FuzzyDecisionTreeClassifier
    m, params, table = cm.select_on_dev(
        lambda fuzziness, max_depth: FuzzyDecisionTreeClassifier(fuzziness=fuzziness, max_depth=max_depth),
        {"fuzziness": b["fuzzytree"]["fuzziness"], "max_depth": b["fuzzytree"]["max_depth"]}, Xtr, ytr, Xdv, ydv,
        fit_kw={"sample_weight": sample_weights(ytr, class_weight_mode())})
    save_results(pd.DataFrame(table), "dev_grid_B7")
    record(rows, "B7", "fuzzytree", "concepts", m, Xdv, ydv, params, {"cx_n_rules": m.get_n_leaves()})

    # B10 ANFIS on top-4 concepts by mutual information (optional, cut first)
    if b["anfis"]["enabled"] and not a.skip_anfis:
        mi = mutual_info_classif(Xtr, ytr, random_state=seed)
        top4 = list(np.argsort(-mi)[: b["anfis"]["n_inputs"]])
        an = ANFIS(b["anfis"]["n_mfs"], b["anfis"]["epochs"], b["anfis"]["lr"], seed).fit(Xtr[:, top4], ytr)
        record(rows, "B10", "ANFIS (top-4)", "concepts", ColumnSelect(an, top4), Xdv, ydv,
               {"inputs": [int(i) for i in top4]})

    # B8 keyword-FDT (Mukhopadhyay-style inputs -> FCM-FPC (T auto) -> our FDT, same grid)
    _, txt_tr = load_texts("train")
    _, txt_dv = load_texts("dev")
    g = load_yaml("fdt_grid.yaml")
    best = None
    ktab = []
    for k in b["keyword_fdt"]["top_k"]:
        kw = KeywordFeatures(k).fit(txt_tr, ytr)
        Ktr, Kdv = kw.transform(txt_tr), kw.transform(txt_dv)
        for D, nmin, beta in itertools.product(g["max_depth"], g["min_support"], g["purity"]):
            mdl = make_fdt({"method": "fcm", "T": "auto", "max_depth": D, "min_support": nmin, "purity": beta,
                            "seed": seed}).fit(Ktr, ytr)
            f = predictive(ydv, mdl.predict(Kdv))["macro_f1"]
            ktab.append({"top_k": k, "max_depth": D, "min_support": nmin, "purity": beta,
                         "n_leaves": mdl.tree_.n_leaves, "dev_macro_f1": f})
            key = (round(f, 10), -mdl.tree_.n_leaves)
            if best is None or key > best[0]:
                best = (key, mdl, kw, {"top_k": k, "max_depth": D, "min_support": nmin, "purity": beta})
    save_results(pd.DataFrame(ktab), "dev_grid_B8")
    _, mdl, kw, params = best
    save_pickle(kw, path("models", "baselines", "B8_keywords.pkl"))
    record(rows, "B8", "Keyword-FDT", "keywords", mdl, kw.transform(txt_dv), ydv,
           {**params, "words": kw.words_})

    # B1/B2 TF-IDF
    if not a.skip_tfidf:
        vec = make_vectorizer(b["tfidf"])
        Ttr = vec.fit_transform(txt_tr)
        Tdv = vec.transform(txt_dv)
        save_pickle(vec, path("models", "baselines", "tfidf_vectorizer.pkl"))
        for bid, kind, name in (("B1", "lr", "TF-IDF + LogReg"), ("B2", "svm", "TF-IDF + LinearSVM")):
            m, C, table = fit_select(kind, Ttr, ytr, Tdv, ydv, logspace(b["tfidf"]["C"]), seed)
            save_results(pd.DataFrame(table), f"dev_grid_{bid}")
            record(rows, bid, name, "text", m, Tdv, ydv, {"C": C})
            print(bid, name, "C=", C)

    # ---- E2 matched complexity: CART with max_leaf_nodes=L, LogReg with <=k non-zero coefficients
    budgets = g["leaf_budgets"]
    for L in budgets:
        m, params, _ = cm.select_on_dev(lambda min_samples_leaf: cm.make_cart(None, min_samples_leaf, L, seed),
                                        {"min_samples_leaf": b["cart"]["min_samples_leaf"]}, Xtr, ytr, Xdv, ydv)
        record(rows, f"E2_CART_L{L}", f"CART (<= {L} leaves)", "concepts", m, Xdv, ydv, params, {"budget": L})
    for k in b["logreg_concepts"]["nnz_budgets"]:
        m, C, nnz = cm.logreg_with_nnz(Xtr, ytr, Xdv, ydv, k, seed)
        if m is not None:
            record(rows, f"E2_LR_k{k}", f"LogReg (<= {k} nnz)", "concepts", m, Xdv, ydv, {"C": C}, {"budget": k})

    save_results(pd.DataFrame(rows), "dev_baselines")


if __name__ == "__main__":
    main()
