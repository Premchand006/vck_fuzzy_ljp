"""M6: FDT dev grid (36 configs), selection by dev macro-F1 (ties -> fewer leaves), weakest-link
pruning curve on dev, rule export. Writes models/fdt_main.pkl, models/fdt_main_config.json,
results/dev_fdt_grid.csv, results/dev_fdt_budgets.csv, results/rules_fdt_main.txt."""
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.data.labels import get_labels  # noqa: E402
from src.eval.metrics import macro_f1, predictive  # noqa: E402
from src.pipeline import active_concepts, concept_data, make_fdt, predict_budget, save_pickle  # noqa: E402
from src.reporting.rules import export_rules  # noqa: E402
from src.utils.io import cfg, load_yaml, path, save_json, save_results  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402


def main():
    c = cfg()
    set_seed(c["seed"])
    g = load_yaml("fdt_grid.yaml")
    feats = active_concepts()
    ids_tr, Ztr = concept_data("train")
    ids_dv, Zdv = concept_data("dev")
    ytr, ydv = get_labels("train", ids_tr), get_labels("dev", ids_dv)
    base = {"method": g["method"], "T": g["T"], "criterion": g["criterion"], "alpha": g["alpha"],
            "min_gain": c["fdt_defaults"]["min_gain"], "aggregation": "vote", "delta": c["fuzzy"]["delta"],
            "seed": c["seed"], "features": feats}
    rows, best = [], None
    for D, nmin, beta in itertools.product(g["max_depth"], g["min_support"], g["purity"]):
        conf = {**base, "max_depth": D, "min_support": nmin, "purity": beta}
        m = make_fdt(conf).fit(Ztr, ytr)
        yhat = m.predict(Zdv)
        f = macro_f1(ydv, yhat)
        nl = m.tree_.n_leaves
        rows.append({"max_depth": D, "min_support": nmin, "purity": beta, "n_leaves": nl,
                     "dev_macro_f1": f, "dev_acc": (yhat == ydv).mean(),
                     "train_acc": (m.predict(Ztr) == ytr).mean()})
        key = (round(f, 10), -nl)
        if best is None or key > best[0]:
            best = (key, m, conf)
    save_results(pd.DataFrame(rows), "dev_fdt_grid")
    model, conf = best[1], best[2]

    # pruning: also consider pruned subtrees of the best tree on dev ("best" model selection, §6.4)
    brows, bbest = [], None
    for n_leaves, collapsed in model.tree_.prune_path_:
        model.tree_.set_collapsed(collapsed)
        f = macro_f1(ydv, model.predict(Zdv))
        brows.append({"n_leaves": n_leaves, "dev_macro_f1": f})
        key = (round(f, 10), -n_leaves)
        if bbest is None or key > bbest[0]:
            bbest = (key, set(collapsed), n_leaves)
    save_results(pd.DataFrame(brows), "dev_fdt_prune_path")
    model.tree_.set_collapsed(bbest[1])
    conf["selected_collapsed"] = sorted(bbest[1])
    conf["selected_n_leaves"] = bbest[2]

    budget_rows = []
    for L in g["leaf_budgets"]:
        P, nl = predict_budget(model, Zdv, L)
        budget_rows.append({"budget": L, "n_leaves": nl, **predictive(ydv, P.argmax(1))})
    save_results(pd.DataFrame(budget_rows), "dev_fdt_budgets")

    save_pickle(model, path("models", "fdt_main.pkl"))
    save_json(conf, path("models", "fdt_main_config.json"))
    export_rules(model, path("results", "rules_fdt_main.txt"))
    print("selected FDT:", {k: conf[k] for k in ("max_depth", "min_support", "purity")},
          "leaves:", model.tree_.n_leaves, "dev macro-F1:", round(bbest[0][0], 4))
    with open(path("docs", "decisions.md"), "a", encoding="utf-8") as f:
        f.write(f"\n- [auto, 05_train_fdt] Dev-selected FDT: D={conf['max_depth']}, n_min={conf['min_support']}, "
                f"beta={conf['purity']}, leaves after dev pruning={bbest[2]}, dev macro-F1={bbest[0][0]:.4f}\n")


if __name__ == "__main__":
    main()
