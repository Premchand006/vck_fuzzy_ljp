"""Dev-side selection and freezing (no test labels):
 - R1 abstention: lambda = dev median n_eff; (a, b) in grid minimising dev AURC; dev quantiles
 - dev selective table for all models (results/dev_selective.csv)
 - ablation models A1-A3, A5, A6, A8-A10, A12 and sensitivity models (fit on train, one factor changed)
 - InLegalBERT median-dev seed (declared before the test run)
 - optional 5x2cv on train U dev (--cv)
 - docs/frozen_config.json (hashes checked by 09_final_eval.py)
"""
import argparse
import datetime
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.feature_selection import mutual_info_classif  # noqa: E402

from src.abstain.scores import TypedAbstainer  # noqa: E402
from src.abstain.selective import aurc, eaurc  # noqa: E402
from src.concepts.inventory import concepts_sha, load_concepts  # noqa: E402
from src.concepts.score_tier1 import build_concept_matrix, load_pairs  # noqa: E402
from src.data.features import doc_order  # noqa: E402
from src.data.labels import get_labels  # noqa: E402
from src.eval.metrics import macro_f1  # noqa: E402
from src.pipeline import (active_concepts, concept_data, load_pickle, main_fdt_config, make_fdt,  # noqa: E402
                          save_pickle)
from src.utils.io import cfg, config_hash, file_sha256, load_json, load_yaml, path, save_json, save_results  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402

VARIANT_SPECS = {"smooth": ("full", 5, "smooth"), "m3": ("full", 3, "max"), "m10": ("full", 10, "max")}


def ensure_variant(split, name):
    """Derive alternative concept features from stored NLI pairs (label-free)."""
    p = path("features", f"concepts_tier1_{name}_{split}.parquet")
    if p.exists():
        return True
    variant, m, agg = VARIANT_SPECS[name]
    if m > cfg()["concepts"]["m_max"]:
        return False
    names = [k.id for k in load_concepts()]
    ids = doc_order(split)
    Z, EV = build_concept_matrix(load_pairs(split), ids, len(names), variant, m, agg, cfg()["concepts"]["smooth_tau"])
    df = pd.DataFrame(Z, columns=names)
    df.insert(0, "doc_id", ids)
    for k, n in enumerate(names):
        df[f"ev_{n}"] = EV[:, k]
    df.to_parquet(p, index=False)
    return True


def selective_row(name, score, proba, y, ids):
    correct = (proba.argmax(1) == y).astype(float)
    return {"model": name, "dev_aurc": aurc(score, correct, ids), "dev_eaurc": eaurc(score, correct, ids),
            "dev_acc": correct.mean(), "dev_macro_f1": macro_f1(y, proba.argmax(1))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", action="store_true", help="run Dietterich 5x2cv on train U dev")
    a = ap.parse_args()
    c = cfg()
    set_seed(c["seed"])
    g = load_yaml("fdt_grid.yaml")
    conf = main_fdt_config()
    feats = active_concepts()
    model = load_pickle(path("models", "fdt_main.pkl"))
    ids_tr, Ztr = concept_data("train")
    ids_dv, Zdv = concept_data("dev")
    ytr, ydv = get_labels("train", ids_tr), get_labels("dev", ids_dv)

    # ---------------- R1 typed abstention on dev ------------------------------------------
    MFdv = model.memberships(Zdv)
    ab = TypedAbstainer().fit_dev(model.tree_, MFdv)
    correct = (model.predict(Zdv) == ydv).astype(float)
    rows, best = [], None
    for a_, b_ in itertools.product(c["abstention"]["ab_grid"], repeat=2):
        s = ab.scores(model.tree_, MFdv, a_, b_)["s_typed"]
        v = aurc(s, correct, ids_dv)
        rows.append({"a": a_, "b": b_, "dev_aurc": v})
        if best is None or v < best[0] - 1e-12 or (abs(v - best[0]) <= 1e-12 and a_ + b_ < sum(best[1])):
            best = (v, (a_, b_))
    save_results(pd.DataFrame(rows), "dev_abstention_grid")
    ab.a, ab.b = best[1]
    save_pickle(ab, path("models", "abstainer.pkl"))
    print(f"R1: lambda={ab.lam:.2f} (a,b)={best[1]} dev AURC={best[0]:.4f}; k75={ab.k75:.3f} nu25={ab.nu25:.3f}")

    # ---------------- dev selective table ---------------------------------------------------
    sel = []
    s = ab.scores(model.tree_, MFdv)
    P = s["mu"]
    sel.append(selective_row("FDT S_marg", s["s_marg"], P, ydv, ids_dv))
    sel.append(selective_row("FDT S_typed", s["s_typed"], P, ydv, ids_dv))
    for bid in ["B3", "B4", "B5", "B6", "B7"]:
        p = path("models", "baselines", f"{bid}.pkl")
        if p.exists():
            m = load_pickle(p)
            Pb = m.predict_proba(Zdv[:, feats])
            sel.append(selective_row(bid, Pb.max(1), Pb, ydv, ids_dv))
    # InLegalBERT median seed (declared in advance of the test run)
    metas = sorted(path("features", "inlegalbert", "x").parent.glob("seed*_meta.json"))
    if metas:
        ms = sorted((load_json(p) for p in metas), key=lambda d: d["best_dev_macro_f1"])
        median_seed = ms[len(ms) // 2]["seed"]
        save_json({"median_seed": median_seed, "seeds": [m["seed"] for m in ms],
                   "dev_macro_f1": [m["best_dev_macro_f1"] for m in ms]}, path("models", "inlegalbert_choice.json"))
        d = pd.read_parquet(path("features", "inlegalbert", f"seed{median_seed}_dev.parquet"))
        d = d.set_index("doc_id").loc[ids_dv]
        Pb = d[["p0", "p1"]].to_numpy()
        sel.append(selective_row(f"InLegalBERT MSP (seed {median_seed})", Pb.max(1), Pb, ydv, ids_dv))
    save_results(pd.DataFrame(sel), "dev_selective")

    # ---------------- ablation + sensitivity models (one factor changed) --------------------
    registry = []

    def add(aid, factor, level, mdl, variant="full", extra=None):
        p = path("models", "ablations", f"{aid}.pkl")
        save_pickle(mdl, p)
        registry.append({"id": aid, "factor": factor, "level": str(level), "pkl": str(p.name),
                         "variant": variant, **(extra or {})})

    base = {k: conf[k] for k in conf if k not in ("selected_collapsed", "selected_n_leaves")}
    add("main", "main", "dev-selected", model)
    for meth in g["ablations"]["A1_method"]:
        add(f"A1_{meth}", "A1 peaks", meth, make_fdt(base, method=meth).fit(Ztr, ytr))
    for T in g["ablations"]["A2_T"]:
        add(f"A2_T{T}", "A2 terms T", T, make_fdt(base, T=T).fit(Ztr, ytr))
    mi = mutual_info_classif(Ztr[:, feats], ytr, random_state=c["seed"])
    order = [feats[i] for i in np.argsort(-mi)]
    for K in g["ablations"]["A3_K"]:
        if K <= len(feats):
            add(f"A3_K{K}", "A3 #concepts", K, make_fdt(base, features=sorted(order[:K])).fit(Ztr, ytr))
    add("A5_crisp", "A5 fuzzy vs crisp", "crisp (argmax terms)", make_fdt(base, crisp=True).fit(Ztr, ytr))
    add("A6_winner", "A6 aggregation", "single winner", make_fdt(base, aggregation="winner").fit(Ztr, ytr))
    add("A9_entropy", "A9 impurity", "entropy", make_fdt(base, criterion="entropy").fit(Ztr, ytr))
    for D in g["ablations"]["A10_depth"]:
        add(f"A10_D{D}", "A10 depth", D, make_fdt(base, max_depth=D).fit(Ztr, ytr))
    for name in ("smooth", "m3", "m10"):
        if all(ensure_variant(s_, name) for s_ in ("train", "dev", "test", "expert")
               if path("features", "pairs", s_, "x").parent.exists()):
            _, Zv = concept_data("train", name)
            factor = "A8 aggregator" if name == "smooth" else "A12 retrieval m"
            add(f"A_{name}", factor, name, make_fdt(base).fit(Zv, ytr), variant=name)
    for al in g["sensitivity"]["alpha"]:
        add(f"S_alpha{al}", "sensitivity alpha", al, make_fdt(base, alpha=al).fit(Ztr, ytr))
    for be in g["sensitivity"]["purity"]:
        add(f"S_beta{be}", "sensitivity beta", be, make_fdt(base, purity=be).fit(Ztr, ytr))
    save_json(registry, path("models", "ablations", "registry.json"))

    # ---------------- optional 5x2cv (cut-list item 6) --------------------------------------
    if a.cv:
        from sklearn.base import clone

        from src.eval.stats import five_by_two_cv
        Xf = np.r_[Ztr, Zdv][:, feats]          # active concepts only, for every model
        y = np.r_[ytr, ydv]
        fdt = make_fdt(base, features=None)      # same dev-selected config, columns pre-selected
        cv_rows = []
        for name, bid in (("LogReg", "B3"), ("CART", "B4"), ("RF", "B5")):
            other = clone(load_pickle(path("models", "baselines", f"{bid}.pkl")))
            res = five_by_two_cv(fdt, other, Xf, y, c["seed"])
            cv_rows.append({"comparison": f"FDT vs {name}", **res})
            print("5x2cv", name, res)
        save_results(pd.DataFrame(cv_rows), "cv5x2")

    # ---------------- freeze ----------------------------------------------------------------
    frozen = {"timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
              "config_hash": config_hash(), "concepts_sha": concepts_sha(),
              "fdt_main_sha": file_sha256(path("models", "fdt_main.pkl")),
              "abstainer": {"a": ab.a, "b": ab.b, "lambda": ab.lam, "k75": ab.k75, "nu25": ab.nu25},
              "fdt_config": conf}
    save_json(frozen, path("docs", "frozen_config.json"))
    print("froze dev-selected configuration -> docs/frozen_config.json")


if __name__ == "__main__":
    main()
