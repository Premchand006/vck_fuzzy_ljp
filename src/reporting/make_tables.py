"""Tables T1-T8 (paper/tables/*.tex) and paper/numbers.tex macros, from results/*.csv only.

Number-provenance rule: the paper may only contain numbers emitted here. Every macro in
numbers.tex carries a comment naming its CSV file, row and column.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from ..eval.stats import holm
from ..utils.io import path, save_results


def _csv(name):
    p = path("results", f"{name}.csv")
    return pd.read_csv(p) if p.exists() else None


def _fmt(v, pct=False, nd=3):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--"
    if isinstance(v, (int, np.integer)):
        return str(v)
    if isinstance(v, (float, np.floating)):
        return f"{100 * v:.1f}" if pct else f"{v:.{nd}f}"
    return str(v).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")


def _pfmt(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def write_table(name, header, rows, caption, label, colspec=None, star=False):
    colspec = colspec or "l" + "r" * (len(header) - 1)
    env = "table*" if star else "table"
    lines = [rf"\begin{{{env}}}[t]", r"\centering", r"\footnotesize", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             rf"\begin{{tabular}}{{{colspec}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}", rf"\end{{{env}}}"]
    p = path("paper/tables", f"{name}.tex")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[table]", p)


# ---------------------------------------------------------------------------------- T1
def t1():
    d, dt = _csv("data_stats"), _csv("data_stats_test")
    if d is None:
        return
    if dt is not None:
        for _, r in dt.iterrows():
            d.loc[d["split"] == r["split"], "pct_accepted"] = r["pct_accepted"]
    rows = [[_fmt(r.split), _fmt(int(r.n_docs)), _fmt(r.pct_accepted, nd=1), _fmt(r.mean_sents, nd=1),
             _fmt(r.median_sents, nd=0), _fmt(r.mean_words, nd=0)] for r in d.itertuples()]
    write_table("T1_data", ["Split", "\\#Docs", "\\% accepted", "Mean sents", "Median sents", "Mean words"],
                rows, "ILDC (IL-TUR CJPE) splits used. Statistics after preprocessing.", "tab:data")


# ---------------------------------------------------------------------------------- T2
def t2():
    d = _csv("main_results")
    if d is None:
        return
    rows = []
    for r in d.itertuples():
        acc = _fmt(r.acc, pct=True)
        f1 = _fmt(r.macro_f1, pct=True)
        if r.model == "InLegalBERT" and hasattr(r, "acc_mean_seeds") and pd.notna(getattr(r, "acc_mean_seeds", np.nan)):
            acc = f"{100 * r.acc_mean_seeds:.1f}$\\pm${100 * r.acc_std_seeds:.1f}"
            f1 = f"{100 * r.f1_mean_seeds:.1f}$\\pm${100 * r.f1_std_seeds:.1f}"
        name = r"\textbf{FDT (ours)}" if r.model == "FDT (ours)" else _fmt(r.model)
        cx = "--" if pd.isna(r.complexity) else f"{int(r.complexity):,}".replace(",", "{,}")
        rows.append([name, _fmt(r.input), acc, f1, cx, _pfmt(r.mcnemar_p_vs_fdt)])
    rows.append([r"\textit{XLNet+BiGRU~\cite{malik2021ildc}}", r"text (ILDC\_multi)", "77.8", "--", "--", "--"])
    write_table("T2_main", ["Model", "Input", "Acc", "Macro-F1", "Size", "$p$ (McNemar vs FDT)"], rows,
                "Main results on the ILDC test set at full coverage. Size = rules/leaves (trees; ensembles: total "
                "leaves), non-zero coefficients (LogReg). InLegalBERT: mean$\\pm$std over 3 seeds; McNemar uses "
                "the median-dev seed. The last row is the published figure of~\\cite{malik2021ildc}, trained on "
                "the larger ILDC\\_multi split; it was not re-run and is not directly comparable.", "tab:main", star=True)


# ---------------------------------------------------------------------------------- T3
def t3():
    d = _csv("matched_complexity")
    if d is None:
        return
    f = d[d["budget"].astype(str).str.isdigit()]
    rows = [[_fmt(str(r.budget)), _fmt(int(r.fdt_leaves)), _fmt(r.fdt_acc, pct=True), _fmt(r.fdt_f1, pct=True),
             _fmt(getattr(r, "cart_leaves", np.nan)), _fmt(getattr(r, "cart_acc", np.nan), pct=True),
             _fmt(getattr(r, "cart_f1", np.nan), pct=True), _pfmt(getattr(r, "mcnemar_p_fdt_vs_cart", np.nan))]
            for r in f.itertuples()]
    write_table("T3_matched", ["$L$", "FDT leaves", "FDT Acc", "FDT F1", "CART leaves", "CART Acc", "CART F1", "$p$"],
                rows, "Matched complexity: FDT pruned to $\\le L$ leaves vs CART with max\\_leaf\\_nodes $=L$ "
                "on identical concepts (test).", "tab:matched")
    l_ = d[~d["budget"].astype(str).str.isdigit()]
    if len(l_):
        rows = [[_fmt(r.budget), _fmt(int(r.lr_nnz)), _fmt(r.lr_acc, pct=True), _fmt(r.lr_f1, pct=True)] for r in l_.itertuples()]
        write_table("T3b_logreg_nnz", ["Budget", "nnz", "Acc", "Macro-F1"], rows,
                    "Sparse logistic regression on concepts at fixed non-zero budgets (test).", "tab:lrnnz")


# ---------------------------------------------------------------------------------- T4
def t4():
    d = _csv("selective")
    if d is None:
        return
    rows = []
    for _, r in d.iterrows():
        m, s = (r["model_score"].split(" | ") + [""])[:2]
        rows.append([_fmt(m), _fmt(s), _fmt(r["aurc"]), _fmt(r["eaurc"])] +
                    [_fmt(r.get(f"acc@{c}", np.nan), pct=True) for c in (90, 80, 70, 50)] + [_fmt(r["ece"])])
    write_table("T4_selective", ["Model", "Score", "AURC", "E-AURC", "Acc@90", "Acc@80", "Acc@70", "Acc@50", "ECE"],
                rows, "Selective prediction on test. Thresholds are dev quantiles (realised test coverage in "
                "results/selective.csv). Lower AURC/E-AURC/ECE is better.", "tab:selective", star=True)


# ---------------------------------------------------------------------------------- T5
def t5():
    d = _csv("ablations")
    if d is None:
        return
    rows = []
    for _, r in d.iterrows():
        au = r.get("aurc_typed") if pd.notna(r.get("aurc_typed", np.nan)) else r.get("aurc_marg", np.nan)
        rows.append([_fmt(r["factor"]), _fmt(r["level"]), _fmt(r["acc"], pct=True), _fmt(r["macro_f1"], pct=True),
                     _fmt(int(r["n_rules"])) if pd.notna(r["n_rules"]) else "--", _fmt(au)])
    write_table("T5_ablations", ["Factor", "Level", "Acc", "Macro-F1", "\\#Rules", "AURC"], rows,
                "Ablations (one factor changed from the dev-selected grid configuration; A1--A12 and sensitivity "
                "rows are refit \\emph{without} the dev-selected weakest-link pruning, hence 9 rather than 7 rules; "
                "all on test, computed once). "
                "AURC uses $S_{\\mathrm{typed}}$ for A7 and sensitivity rows, $S_{\\mathrm{marg}}$ otherwise.",
                "tab:ablations", colspec="llrrrr", star=True)


# ---------------------------------------------------------------------------------- T6
def t6():
    d = _csv("leakage")
    if d is None:
        return
    rows = [[_fmt(r.features), _fmt(r.model), _fmt(r.acc, pct=True), _fmt(r.macro_f1, pct=True),
             "--" if pd.isna(r.delta_acc_vs_full) else f"{100 * r.delta_acc_vs_full:+.1f}"] for r in d.itertuples()]
    write_table("T6_leakage", ["Features", "Model", "Acc", "Macro-F1", "$\\Delta$Acc vs full"], rows,
                "Leakage audit: G1 (case-profile) vs G1+G2 (court-reasoning) concepts, first vs second half of the "
                "judgment, and an outcome-lexicon probe (test).", "tab:leakage", colspec="llrrr")


# ---------------------------------------------------------------------------------- T7
def t7():
    d = _csv("alignment")
    if d is None:
        return
    d = d[d["token_f1_thr"] == 0.5]
    rows = [[_fmt(r.method), _fmt(r.precision, nd=3), f"[{r.prec_ci_lo:.3f}, {r.prec_ci_hi:.3f}]",
             _fmt(r.hit_rate, nd=3), f"[{r.hit_ci_lo:.3f}, {r.hit_ci_hi:.3f}]"] for r in d.itertuples()]
    n = int(d["n_docs"].iloc[0]) if len(d) else 0
    write_table("T7_alignment", ["Method", "Precision", "95\\% CI", "Hit-rate", "95\\% CI"], rows,
                f"Exploratory alignment of rule-evidence sentences with ILDC\\_expert salient sentences (n = {n}; "
                "token-F1 $\\ge$ 0.5).", "tab:alignment")


# ---------------------------------------------------------------------------------- T8
def t8(max_rules=8):
    p = path("results", "rules_fdt_main.txt")
    if not p.exists():
        return
    lines = [l for l in p.read_text(encoding="utf-8").splitlines() if l.startswith("R")]
    rx = re.compile(r"^(R\d+): IF (.*) THEN outcome is (\w+) \(CF=([-\d.]+), support=([\d.]+)\)")
    parsed = [m.groups() for m in map(rx.match, lines) if m]
    parsed.sort(key=lambda g: -float(g[4]))
    def ante(s):
        # escape LaTeX specials per condition first, then join with a math wedge
        return " $\\wedge$ ".join(_fmt(cond.replace(" is ", ": ")) for cond in s.split(" AND "))
    rows = [[g[0], ante(g[1]), g[2][:3], f"{float(g[3]):.2f}", f"{float(g[4]):.0f}"] for g in parsed[:max_rules]]
    write_table("T8_rules", ["Rule", "Antecedent", "Out", "CF", "Support"], rows,
                "Highest-support rules of the dev-selected FDT (support = fuzzy number of training cases).",
                "tab:rules", colspec="lp{5.2in}lrr", star=True)


# ---------------------------------------------------------------------------------- hypotheses
def hypotheses():
    parts = [d for d in (_csv("hypotheses_09"), _csv("hypotheses_10"), _csv("hypotheses_11")) if d is not None]
    if not parts:
        return None
    H = pd.concat(parts, ignore_index=True)
    H["p_holm"] = holm(H["p_test"].to_numpy(float))
    H["supported_holm_0.05"] = H["p_holm"] < 0.05
    if "rule_condition_met" in H:
        m = H["H"] == "H2"
        H.loc[m, "supported_holm_0.05"] = H.loc[m, "supported_holm_0.05"] & H.loc[m, "rule_condition_met"].astype(bool)
    keep = [c for c in ["H", "statement", "diff", "ci_lo", "ci_hi", "margin", "p_test", "p_holm",
                        "supported_holm_0.05"] if c in H]
    save_results(H[keep], "hypotheses")
    rows = [[r["H"], _fmt(r["statement"]).replace("<=", "$\\le$").replace(">", "$>$").replace("<", "$<$"),
             f"{r['diff']:+.3f}", f"[{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]", _pfmt(r["p_holm"]),
             "yes" if r["supported_holm_0.05"] else "no"] for _, r in H[keep].iterrows()]
    write_table("T9_hypotheses", ["H", "Pre-registered statement", "$d$", "95\\% CI", "$p_{\\mathrm{Holm}}$", "Supported"],
                rows, "Pre-registered hypotheses (one-sided tests in the registered direction; Holm-corrected).",
                "tab:hypotheses", colspec="lp{3.2in}rrrl", star=True)
    return H


# ---------------------------------------------------------------------------------- macros
def numbers_tex(H=None):
    out = ["% AUTO-GENERATED by scripts/12_make_paper_assets.py - do not edit by hand.",
           "% Each macro: value  % source CSV, row, column"]

    words = dict(zip("0123456789", ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]))

    def mac(name, val, src):
        name = "".join(words.get(ch, ch) for ch in name)       # LaTeX macro names: letters only
        name = re.sub(r"[^A-Za-z]", "", name)
        out.append(f"\\newcommand{{\\{name}}}{{{val}}}  % {src}")

    d = _csv("main_results")
    if d is not None:
        for _, r in d.iterrows():
            key = re.sub(r"[^A-Za-z]", "", r["model"].replace("(ours)", "")) or "X"
            mac(f"Acc{key}", f"{100 * r['acc']:.1f}", f"main_results.csv, model={r['model']}, acc")
            mac(f"Fone{key}", f"{100 * r['macro_f1']:.1f}", f"main_results.csv, model={r['model']}, macro_f1")
    ds = _csv("data_stats")
    if ds is not None:
        for _, r in ds.iterrows():
            mac(f"N{r['split'].capitalize()}", f"{int(r['n_docs']):,}".replace(",", "{,}"),
                f"data_stats.csv, split={r['split']}, n_docs")
    s = _csv("selective")
    if s is not None:
        for _, r in s.iterrows():
            key = re.sub(r"[^A-Za-z]", "", r["model_score"])
            mac(f"Aurc{key}", f"{r['aurc']:.3f}", f"selective.csv, model_score={r['model_score']}, aurc")
    it = _csv("interpretability")
    if it is not None:
        mac("FDTrules", int(it["n_rules"].iloc[0]), "interpretability.csv, row 0, n_rules")
        mac("FDTrulelen", f"{it['mean_rule_len'].iloc[0]:.2f}", "interpretability.csv, row 0, mean_rule_len")
    if H is not None:
        for _, r in H.iterrows():
            mac(f"Hyp{r['H']}diff", f"{r['diff']:+.3f}", f"hypotheses.csv, H={r['H']}, diff")
            mac(f"Hyp{r['H']}pholm", _pfmt(r["p_holm"]), f"hypotheses.csv, H={r['H']}, p_holm")
    from .posthoc_tables import extra_macros, posthoc_macros
    extra_macros(mac)
    posthoc_macros(mac)
    p = path("paper", "numbers.tex")
    p.write_text("\n".join(out) + "\n", encoding="utf-8")
    print("[numbers]", p)


def all_tables():
    from .posthoc_tables import t10_dedup, t11_dominance
    for f in (t1, t2, t3, t4, t5, t6, t7, t8, t10_dedup, t11_dominance):
        try:
            f()
        except Exception as e:  # noqa: BLE001
            print(f"[table] {f.__name__} skipped: {type(e).__name__}: {e}")
    H = hypotheses()
    numbers_tex(H)
