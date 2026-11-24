"""E4 leakage audit (spec §6.8, §7.10): R2 concept groups (G1 vs G1+G2), position audit
(first / second half of the judgment), outcome-lexicon probe. Same model configurations as the
main run, refit on train only - no retuning. Reads test labels (allowed: script 10).
Writes results/leakage.csv (T6) and results/hypotheses_10.csv (H6)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402

from src.concepts.inventory import load_concepts  # noqa: E402
from src.data.features import load_texts  # noqa: E402
from src.data.labels import enable_test_access, get_labels  # noqa: E402
from src.eval.leakage import fit_probe, lexicon_counts, probe_predict_proba  # noqa: E402
from src.eval.metrics import fast_macro_f1  # noqa: E402
from src.eval.stats import paired_bootstrap  # noqa: E402
from src.pipeline import active_concepts, concept_data, load_pickle, main_fdt_config, make_fdt  # noqa: E402
from src.utils.io import cfg, load_yaml, path, save_results  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402


def main():
    enable_test_access("scripts/10_leakage_audit.py")
    c = cfg()
    set_seed(c["seed"])
    conf = {k: v for k, v in main_fdt_config().items() if k not in ("selected_collapsed", "selected_n_leaves")}
    concepts = load_concepts()
    act = active_concepts()
    g1 = [k for k in act if concepts[k].group == "G1"]
    ids_tr, Ztr = concept_data("train")
    ids_te, Zte = concept_data("test")
    ytr, yte = get_labels("train", ids_tr), get_labels("test", ids_te)
    n = len(yte)
    B = c["stats"]["bootstrap_B"]
    lin = {bid: load_pickle(path("models", "baselines", f"{bid}.pkl")) for bid in ("B3", "B5")
           if path("models", "baselines", f"{bid}.pkl").exists()}

    rows, preds = [], {}

    def run(label, Xtr_full, Xte_full, cols):
        m = make_fdt(conf, features=cols).fit(Xtr_full, ytr)
        yh = m.predict(Xte_full)
        preds[("FDT", label)] = yh
        rows.append({"features": label, "model": "FDT", "acc": (yh == yte).mean(), "macro_f1": fast_macro_f1(yte, yh),
                     "n_rules": m.tree_.n_leaves})
        for bid, base in lin.items():
            mm = clone(base).fit(Xtr_full[:, cols], ytr)
            yb = mm.predict(Xte_full[:, cols])
            preds[(bid, label)] = yb
            rows.append({"features": label, "model": {"B3": "Sparse LogReg", "B5": "Random Forest"}[bid],
                         "acc": (yb == yte).mean(), "macro_f1": fast_macro_f1(yte, yb)})

    run("G1+G2 (full text)", Ztr, Zte, act)
    run("G1 only (full text)", Ztr, Zte, g1)
    for half in ("first", "second"):
        try:
            _, Zt = concept_data("train", half)
            _, Zs = concept_data("test", half)
            run(f"G1+G2 ({half} half)", Zt, Zs, act)
        except FileNotFoundError:
            print("missing position features for", half)

    # outcome-lexicon probe on full text
    phrases = load_yaml("baselines.yaml")["lexicon_probe"]["phrases"]
    _, ttr = load_texts("train")
    _, tte = load_texts("test")
    Ltr, Lte = lexicon_counts(ttr, phrases), lexicon_counts(tte, phrases)
    pr = fit_probe(Ltr, ytr, c["seed"])
    yl = probe_predict_proba(pr, Lte).argmax(1)
    rows.append({"features": "outcome lexicon only", "model": "LogReg", "acc": (yl == yte).mean(),
                 "macro_f1": fast_macro_f1(yte, yl)})
    df = pd.DataFrame(rows)
    full = df[df["features"] == "G1+G2 (full text)"].set_index("model")["acc"]
    df["delta_acc_vs_full"] = [r.acc - full.get(r.model, np.nan) for r in df.itertuples()]
    save_results(df, "leakage")
    save_results(pd.DataFrame({"phrase": phrases, "coef": pr.coef_.ravel()}), "lexicon_probe_coefs")

    # H6: Acc(G1+G2) - Acc(G1) >= 0.05
    a, b = preds[("FDT", "G1+G2 (full text)")], preds[("FDT", "G1 only (full text)")]
    r = paired_bootstrap(lambda i: (a[i] == yte[i]).mean() - (b[i] == yte[i]).mean(), n, B, c["seed"], margin=0.05)
    save_results(pd.DataFrame([{"H": "H6", "statement": "Acc(FDT,G1+G2) - Acc(FDT,G1) > 0.05",
                                "direction": "greater", **r, "p_test": r["p_greater"]}]), "hypotheses_10")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
