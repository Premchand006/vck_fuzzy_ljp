"""POST-HOC tables and macros (P1-P8, docs/decisions.md; results written by scripts/13_posthoc.py),
plus macros for secondary results the paper text cites. Kept apart from make_tables.py so the
pre-registered tables stay visibly separate. Every table here is captioned "Post-hoc".
"""
from __future__ import annotations

import pandas as pd

from .make_tables import _csv, _fmt, _pfmt, write_table


def t10_dedup():
    d = _csv("posthoc_dedup")
    if d is None:
        return
    rows = [[_fmt(r.model), _fmt(r.acc_full, pct=True), _fmt(r.acc_dedup, pct=True), _fmt(r.f1_dedup, pct=True),
             _fmt(r.acc_on_dups, pct=True),
             "--" if pd.isna(r.dacc_vs_fdt_dedup) else f"{100 * r.dacc_vs_fdt_dedup:+.1f}",
             _pfmt(r.mcnemar_p_vs_fdt_dedup)] for r in d.itertuples()]
    n = int(d["n_dups"].iloc[0])
    write_table("T10_dedup", ["Model", "Acc (all)", "Acc (dedup)", "F1 (dedup)", "Acc (dups)",
                              "$\\Delta$Acc", "McNemar $p$"], rows,
                f"\\emph{{Post-hoc.}} Test results without the {n} test judgments that have a near-duplicate "
                "(TF-IDF cosine $\\ge 0.9$, vectoriser fit on train text only) in the training split. "
                "$\\Delta$Acc: model $-$ FDT on the de-duplicated set; McNemar vs the FDT on the same set.",
                "tab:dedup", colspec="lrrrrrr")


def t11_dominance():
    d = _csv("posthoc_dominance")
    if d is None:
        return
    g1 = d[(d["group"] == "G1") & d["model"].str.startswith("LogReg")].sort_values("test_acc")
    best_g1 = g1.iloc[-1]
    keep = [d[(d["concepts"] == "C13") & d["model"].str.startswith("LogReg")].iloc[0], best_g1]
    keep += [d[d["concepts"] == k].iloc[0] for k in ("G1 only", "G2 only", "all but C13", "all concepts")]
    rows = [[_fmt(r["model"]) + (" (best G1)" if r["model"] == best_g1["model"] else ""),
             _fmt(r["dev_acc"], pct=True), _fmt(r["test_acc"], pct=True), _fmt(r["test_f1"], pct=True)] for r in keep]
    write_table("T11_dominance", ["Inputs (class-weighted LogReg)", "Dev acc", "Test acc", "Test F1"], rows,
                "\\emph{Post-hoc.} Where the concept signal lives: single-concept and concept-group models "
                "(fit on train).", "tab:dominance", colspec="lrrr")


def _g(d, **kw):
    m = pd.Series(True, index=d.index)
    for k, v in kw.items():
        m &= d[k] == v
    return d[m].iloc[0]


def posthoc_macros(mac):
    d = _csv("posthoc_dedup")
    if d is not None:
        r = d.set_index("model")
        mac("NDupTest", int(r["n_dups"].iloc[0]), "posthoc_dedup.csv, n_dups")
        for m, k in (("FDT (ours)", "FDT"), ("TF-IDF + LogReg", "TFIDFLR"), ("TF-IDF + LinearSVM", "TFIDFSVM"),
                     ("InLegalBERT", "BERT")):
            mac(f"AccDedup{k}", f"{100 * r.loc[m, 'acc_dedup']:.1f}", f"posthoc_dedup.csv, model={m}, acc_dedup")
            mac(f"AccOnDups{k}", f"{100 * r.loc[m, 'acc_on_dups']:.1f}", f"posthoc_dedup.csv, model={m}, acc_on_dups")
        for m, k in (("TF-IDF + LogReg", "TFIDFLR"), ("InLegalBERT", "BERT")):
            mac(f"DaccDedup{k}", f"{100 * r.loc[m, 'dacc_vs_fdt_dedup']:+.1f}", f"posthoc_dedup.csv, model={m}, dacc")
            mac(f"DaccDedup{k}CI", f"[{100 * r.loc[m, 'dacc_ci_lo']:+.1f}, {100 * r.loc[m, 'dacc_ci_hi']:+.1f}]",
                f"posthoc_dedup.csv, model={m}, dacc CI")
    n = _csv("posthoc_neardup_docs")
    if n is not None:
        for s in ("dev", "test"):
            m = n["split"] == s
            mac(f"NDup{s.capitalize()}Split", int(m.sum()), f"posthoc_neardup_docs.csv, split={s}, count")
            mac(f"DupSameLabel{s.capitalize()}", f"{100 * n.loc[m, 'same_label_as_train'].mean():.1f}",
                f"posthoc_neardup_docs.csv, split={s}, mean same_label_as_train")
    d = _csv("posthoc_dominance")
    if d is not None:
        mac("AccCThirteenOnly", f"{100 * _g(d, model='LogReg on C13 only')['test_acc']:.1f}",
            "posthoc_dominance.csv, LogReg on C13 only, test_acc")
        mac("AccGOneOnlyLR", f"{100 * _g(d, concepts='G1 only')['test_acc']:.1f}", "posthoc_dominance.csv, G1 only, test_acc")
        mac("AccAllButCThirteen", f"{100 * _g(d, concepts='all but C13')['test_acc']:.1f}",
            "posthoc_dominance.csv, all but C13, test_acc")
        mac("AccBestGOneSingle", f"{100 * d[d['group'] == 'G1']['test_acc'].max():.1f}",
            "posthoc_dominance.csv, max over G1 single concepts, test_acc")
        mac("AgreeFDTCThirteen", f"{100 * _g(d, model='C13 > dev threshold')['agreement_with_fdt']:.1f}",
            "posthoc_dominance.csv, C13 > dev threshold, agreement_with_fdt")
    d = _csv("posthoc_fuzzy_crisp")
    if d is not None:
        for i, k in ((0, "Crisp"), (1, "Winner")):
            r = d.iloc[i]
            mac(f"DAurc{k}", f"{r['d_aurc']:+.3f}", f"posthoc_fuzzy_crisp.csv, row {i}, d_aurc")
            mac(f"DAurc{k}CI", f"[{r['d_aurc_ci_lo']:+.3f}, {r['d_aurc_ci_hi']:+.3f}]", f"posthoc_fuzzy_crisp.csv, row {i}, CI")
            mac(f"DAcc{k}", f"{100 * r['d_acc']:+.1f}", f"posthoc_fuzzy_crisp.csv, row {i}, d_acc (points)")
            mac(f"DAcc{k}CI", f"[{100 * r['d_acc_ci_lo']:+.1f}, {100 * r['d_acc_ci_hi']:+.1f}]",
                f"posthoc_fuzzy_crisp.csv, row {i}, d_acc CI")
            mac(f"Aurc{k}Alt", f"{r['aurc_alt']:.3f}", f"posthoc_fuzzy_crisp.csv, row {i}, aurc_alt")
        mac("AurcFuzzyUnpruned", f"{d.iloc[0]['aurc_fuzzy_vote']:.3f}", "posthoc_fuzzy_crisp.csv, aurc_fuzzy_vote")
        mac("NDistinctCrisp", int(d.iloc[0]["n_distinct_scores_alt"]), "posthoc_fuzzy_crisp.csv, n_distinct_scores_alt")
        mac("NDistinctFuzzy", f"{int(d.iloc[0]['n_distinct_scores_fuzzy']):,}".replace(",", "{,}"),
            "posthoc_fuzzy_crisp.csv, n_distinct_scores_fuzzy")
    d = _csv("posthoc_h1_matched")
    if d is not None:
        r = d.iloc[0]
        mac("HOneMatchedDiff", f"{r['diff']:+.3f}", "posthoc_h1_matched.csv, diff")
        mac("HOneMatchedCI", f"[{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]", "posthoc_h1_matched.csv, CI")
        mac("HOneMatchedBudgets", str(r["budgets"]).replace(",", ", "), "posthoc_h1_matched.csv, budgets")
    d = _csv("posthoc_cv")
    if d is not None:
        r = d.set_index("model")
        for m, k in (("FDT", "FDT"), ("Sparse LogReg", "LR"), ("CART", "CART"), ("Random Forest", "RF")):
            mac(f"CVFone{k}", f"{100 * r.loc[m, 'cv_f1_mean']:.1f}", f"posthoc_cv.csv, model={m}, cv_f1_mean")
            mac(f"CVFoneSD{k}", f"{100 * r.loc[m, 'cv_f1_sd']:.1f}", f"posthoc_cv.csv, model={m}, cv_f1_sd")
        for m, k in (("Sparse LogReg", "LR"), ("CART", "CART"), ("Random Forest", "RF")):
            mac(f"FiveTwoP{k}", f"{r.loc[m, '5x2cv_p']:.3f}", f"posthoc_cv.csv, model={m}, 5x2cv_p")
    d = _csv("posthoc_alignment")
    if d is not None:
        def g(s, met, comp, col):
            return _g(d, salient_set=s, metric=met, comparator=comp)[col]
        mac("AlignAnyBase", f"{100 * g('any1', 'prec', 'random', 'base_rate'):.1f}", "posthoc_alignment.csv, any1, base_rate")
        mac("AlignConsBase", f"{100 * g('consensus3', 'prec', 'random', 'base_rate'):.1f}",
            "posthoc_alignment.csv, consensus3, base_rate")
        mac("AlignConsFDT", f"{100 * g('consensus3', 'prec', 'random', 'fdt'):.1f}", "posthoc_alignment.csv, consensus3, fdt prec")
        mac("AlignConsRandom", f"{100 * g('consensus3', 'prec', 'random', 'comparator_value'):.1f}",
            "posthoc_alignment.csv, consensus3, random prec")
        mac("AlignConsLast", f"{100 * g('consensus3', 'prec', 'last', 'comparator_value'):.1f}",
            "posthoc_alignment.csv, consensus3, last prec")
        mac("AlignConsDiffCI", f"[{100 * g('consensus3', 'prec', 'random', 'ci_lo'):+.1f}, "
                               f"{100 * g('consensus3', 'prec', 'random', 'ci_hi'):+.1f}]",
            "posthoc_alignment.csv, consensus3, prec vs random, CI")
        mac("AlignConsP", _pfmt(g("consensus3", "prec", "random", "p_greater")),
            "posthoc_alignment.csv, consensus3, prec vs random, p_greater")
        mac("AlignROneFDT", f"{100 * g('rank1', 'prec', 'random', 'fdt'):.1f}", "posthoc_alignment.csv, rank1, fdt prec")
        mac("AlignROneRandom", f"{100 * g('rank1', 'prec', 'random', 'comparator_value'):.1f}",
            "posthoc_alignment.csv, rank1, random prec")
        mac("AlignROneLast", f"{100 * g('rank1', 'prec', 'last', 'comparator_value'):.1f}",
            "posthoc_alignment.csv, rank1, last prec")
    d = _csv("posthoc_permutation")
    if d is not None:
        mac("PermAccMean", f"{100 * d['test_acc'].mean():.1f}", "posthoc_permutation.csv, mean test_acc")
        mac("PermAccMax", f"{100 * d['test_acc'].max():.1f}", "posthoc_permutation.csv, max test_acc")
        mac("NPerm", len(d), "posthoc_permutation.csv, rows")
    d = _csv("posthoc_bert")
    if d is not None:
        r = d[d["median_seed"]].iloc[0]
        mac("BertPredAcc", f"{100 * r['test_pred_accepted_rate']:.1f}", "posthoc_bert.csv, median seed, test_pred_accepted_rate")
        mac("BertConf", f"{100 * r['mean_confidence']:.1f}", "posthoc_bert.csv, median seed, mean_confidence")
        mac("BertNLastEpoch", int(d["best_is_last_epoch"].sum()), "posthoc_bert.csv, count best_is_last_epoch")
    d = _csv("posthoc_bert_e6")                      # P9: 6-epoch retrain (post-hoc)
    if d is not None:
        r = d[d["median_seed"]].iloc[0]
        src = "posthoc_bert_e6.csv, median seed"
        mac("BertSixSeed", int(r["seed"]), f"{src}, seed")
        mac("BertSixDevFone", f"{100 * r['dev_macro_f1']:.1f}", f"{src}, dev_macro_f1")
        mac("BertSixAcc", f"{100 * r['test_acc']:.1f}", f"{src}, test_acc")
        mac("BertSixFone", f"{100 * r['test_f1']:.1f}", f"{src}, test_f1")
        mac("BertSixECE", f"{r['ece']:.3f}", f"{src}, ece")
        mac("BertSixPredAcc", f"{100 * r['pred_accepted_rate']:.1f}", f"{src}, pred_accepted_rate")
        mac("BertSixMcNemarP", f"{r['mcnemar_p_vs_fdt']:.4f}", f"{src}, mcnemar_p_vs_fdt")
        for k, s in (("Full", "full"), ("Dedup", "dedup")):
            mac(f"BertSixDacc{k}", f"{100 * r[f'dacc_vs_fdt_{s}']:+.1f}", f"{src}, dacc_vs_fdt_{s} (points)")
            mac(f"BertSixDacc{k}CI", f"[{100 * r[f'dacc_ci_lo_{s}']:+.1f}, {100 * r[f'dacc_ci_hi_{s}']:+.1f}]",
                f"{src}, dacc CI {s}")
        mac("BertSixDaccMin", f"{100 * d['dacc_vs_fdt_full'].min():+.1f}", "posthoc_bert_e6.csv, min over seeds, dacc full")
        mac("BertSixDaccMax", f"{100 * d['dacc_vs_fdt_full'].max():+.1f}", "posthoc_bert_e6.csv, max over seeds, dacc full")
        mac("BertSixBestEpochs", ", ".join(str(int(e)) for e in d.sort_values("seed")["best_epoch"]),
            "posthoc_bert_e6.csv, best_epoch per seed (13, 42, 2026)")
        mac("BertSixNLastEpoch", int((d["best_epoch"] == d["n_epochs"]).sum()),
            "posthoc_bert_e6.csv, count best_epoch == n_epochs")


def extra_macros(mac):
    """Pre-registered or secondary results that the paper text cites (not post-hoc)."""
    d = _csv("leakage")
    if d is not None:
        f = d[d["model"] == "FDT"].set_index("features")
        for feat, k in (("G1 only (full text)", "GOne"), ("G1+G2 (first half)", "FirstHalf"),
                        ("G1+G2 (second half)", "SecondHalf")):
            mac(f"AccFDT{k}", f"{100 * f.loc[feat, 'acc']:.1f}", f"leakage.csv, FDT, {feat}, acc")
        mac("AccLexicon", f"{100 * _g(d, features='outcome lexicon only')['acc']:.1f}", "leakage.csv, outcome lexicon only, acc")
    it = _csv("interpretability")
    if it is not None:
        mac("FDTconcepts", int(it["n_concepts_used"].iloc[0]), "interpretability.csv, n_concepts_used")
        mac("FDTdepth", int(it["depth"].iloc[0]), "interpretability.csv, depth")
    s = _csv("selective")
    if s is not None:
        r = s.set_index("model_score")
        for m, k in (("FDT (ours) | S_marg", "FDT"), ("Sparse LogReg | max prob", "LR"), ("InLegalBERT | max prob", "BERT")):
            mac(f"AccEighty{k}", f"{100 * r.loc[m, 'acc@80']:.1f}", f"selective.csv, {m}, acc@80")
            mac(f"ECE{k}", f"{r.loc[m, 'ece']:.3f}", f"selective.csv, {m}, ece")
    a = _csv("abstention_types")
    if a is not None:
        r = a.set_index("type")
        mac("ShareConflict", f"{100 * r.loc['conflict', 'share_of_abstained']:.0f}", "abstention_types.csv, conflict, share")
        mac("ErrConflict", f"{100 * r.loc['conflict', 'error_rate_if_predicted']:.0f}", "abstention_types.csv, conflict, error")
        mac("ErrPredicted", f"{100 * r.loc['predicted (not abstained)', 'error_rate_if_predicted']:.0f}",
            "abstention_types.csv, predicted, error")
    sp = _csv("concept_spotcheck")
    if sp is not None and "relevant" in sp:
        mac("SpotPrec", f"{100 * pd.to_numeric(sp['relevant'], errors='coerce').mean():.0f}",
            "concept_spotcheck.csv, mean relevant")
