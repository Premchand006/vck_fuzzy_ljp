"""Figures F2-F7 (spec §13.2) from results/*.csv only. One function per figure.

Style: IEEE single column (3.5 in). Categorical colours = validated reference palette
(dataviz skill; light mode, adjacent-pair CVD dE >= 9.1). Three slots are < 3:1 against the
surface, so every series also gets a distinct line style/marker and a legend, and every
plotted number is also in a table (relief rule).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..utils.io import path

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
STYLES = ["-", "--", "-.", ":", (0, (5, 1, 1, 1)), (0, (1, 1))]
MARKERS = ["o", "s", "^", "D", "v", "P"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
DIVERGING = ["#2a78d6", "#f0efec", "#e34948"]   # cool pole, neutral grey midpoint, warm pole


def _style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.5,
        "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 300,
    })


def _save(fig, name):
    p = path("figures", f"{name}.pdf")
    fig.savefig(p)
    fig.savefig(path("figures", f"{name}.png"))
    print("[figure]", p)


def _csv(name):
    p = path("results", f"{name}.csv")
    return pd.read_csv(p) if p.exists() else None


def f2_membership_functions(concept_ids=None):
    import matplotlib.pyplot as plt

    from ..fuzzy.fuzzifier import StrongTriangularFuzzifier, memberships
    _style()
    fq_p, ff_p = path("models", "fuzzifier_quantile_T3.json"), path("models", "fuzzifier_fcm_T3.json")
    if not fq_p.exists():
        return
    fq = StrongTriangularFuzzifier.from_json(fq_p.read_text())
    ff = StrongTriangularFuzzifier.from_json(ff_p.read_text()) if ff_p.exists() else None
    diag = _csv("concept_diagnostics")
    if concept_ids is None:
        if diag is not None and diag["pointbiserial_r"].notna().any():
            concept_ids = diag.reindex(diag["pointbiserial_r"].abs().sort_values(ascending=False).index)["concept"].head(4).tolist()
        else:
            concept_ids = fq.names_[:4]
    from matplotlib.lines import Line2D
    # colour follows the linguistic TERM (entity), line style follows the peak-placement METHOD,
    # so a term keeps its colour even when the degeneracy guard merges terms (T=3 -> T=2).
    order = ["Very Low", "Low", "Medium-Low", "Medium", "Medium-High", "High", "Very High", "Any"]
    term_color = {"Low": SERIES[0], "Medium": SERIES[1], "High": SERIES[2], "Very Low": SERIES[3],
                  "Very High": SERIES[4], "Medium-Low": SERIES[5], "Medium-High": SERIES[5], "Any": MUTED}
    fig, axes = plt.subplots(2, 2, figsize=(3.5, 2.9), sharex=True, sharey=True, constrained_layout=True)
    x = np.linspace(0, 1, 401)
    seen = set()
    for ax, cid in zip(axes.ravel(), concept_ids):
        k = fq.names_.index(cid)
        for f, ls, lw in ((fq, "-", 1.5), (ff, "--", 1.0)):
            if f is None:
                continue
            M = memberships(x, f.peaks_[k])
            for t, lab in enumerate(f.term_labels(k)):
                ax.plot(x, M[:, t], color=term_color.get(lab, MUTED), ls=ls, lw=lw)
                seen.add(lab)
        ax.set_title(cid, color=INK, pad=2)
        ax.set_ylim(-0.03, 1.05)
    for ax in axes[1]:
        ax.set_xlabel("concept score $z_k$")
    for ax in axes[:, 0]:
        ax.set_ylabel("membership")
    handles = [Line2D([], [], color=term_color[l], lw=1.5, label=l) for l in order if l in seen]
    handles += [Line2D([], [], color=MUTED, ls="-", lw=1.5, label="quantile peaks")]
    if ff is not None:
        handles += [Line2D([], [], color=MUTED, ls="--", lw=1.0, label="FCM peaks")]
    fig.legend(handles=handles, loc="outside upper center", ncol=3)
    _save(fig, "F2_membership_functions")
    plt.close(fig)


def f3_accuracy_vs_rules():
    import matplotlib.pyplot as plt
    _style()
    d = _csv("matched_complexity")
    if d is None:
        return
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    f = d.dropna(subset=["fdt_leaves"]) if "fdt_leaves" in d else pd.DataFrame()
    if len(f):
        ax.plot(f["fdt_leaves"], f["fdt_f1"], color=SERIES[0], ls=STYLES[0], marker=MARKERS[0], ms=4, label="FDT (ours)")
    if "cart_leaves" in d:
        cdf = d.dropna(subset=["cart_leaves"])
        ax.plot(cdf["cart_leaves"], cdf["cart_f1"], color=SERIES[1], ls=STYLES[1], marker=MARKERS[1], ms=4,
                label="CART (leaves)")
    if "lr_nnz" in d:
        l_ = d.dropna(subset=["lr_nnz"]).sort_values("lr_nnz")
        ax.plot(l_["lr_nnz"], l_["lr_f1"], color=SERIES[2], ls=STYLES[2], marker=MARKERS[2], ms=4,
                label="Sparse LogReg (non-zero coef.)")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("model size (rules / leaves / non-zero coefficients)")
    ax.set_ylabel("test macro-F1")
    ax.legend(loc="lower right")
    _save(fig, "F3_f1_vs_rules")
    plt.close(fig)


def f4_risk_coverage(keep=None):
    import matplotlib.pyplot as plt
    _style()
    d = _csv("risk_curves")
    if d is None:
        return
    keep = keep or ["FDT (ours) | S_marg", "FDT (ours) | S_typed", "Sparse LogReg | max prob",
                    "Random Forest | max prob", "InLegalBERT | max prob"]
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    for i, name in enumerate([k for k in keep if k in set(d["model_score"])]):
        s = d[d["model_score"] == name]
        ax.plot(s["coverage"], s["risk"], color=SERIES[i], ls=STYLES[i], label=name.replace(" | ", ", "))
    ax.set_xlabel("coverage")
    ax.set_ylabel("selective risk (error rate)")
    ax.set_xlim(0.05, 1.0)
    ax.legend(loc="upper left", fontsize=6)
    _save(fig, "F4_risk_coverage")
    plt.close(fig)


def f5_abstention_types():
    import matplotlib.pyplot as plt
    _style()
    d = _csv("abstention_types")
    if d is None:
        return
    # one panel: error rate the FDT WOULD have had on each abstention type (n in the label);
    # the grey reference bar is the error rate on the cases it did predict.
    fig, ax = plt.subplots(figsize=(3.5, 1.6))
    labels = [f"{t} (n={int(n)})" if t != "predicted (not abstained)" else f"predicted cases (n={int(n)})"
              for t, n in zip(d["type"], d["n"])]
    colors = [MUTED if t == "predicted (not abstained)" else SERIES[0] for t in d["type"]]
    y = np.arange(len(d))
    vals = d["error_rate_if_predicted"].fillna(0).to_numpy()
    ax.barh(y, vals, color=colors, height=0.6)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("error rate if predicted (test, 80% coverage)")
    for i, v in enumerate(d["error_rate_if_predicted"]):
        ax.text(0 if pd.isna(v) else v, i, " n/a" if pd.isna(v) else f" {v:.2f}", va="center", fontsize=6, color=INK)
    ax.set_xlim(0, max(0.05, float(np.nanmax(vals)) * 1.25))
    _save(fig, "F5_abstention_types")
    plt.close(fig)


def f6_worked_example(doc):
    """doc: dict(concepts=[...], z=[...], title=str) prepared by reporting.examples."""
    import matplotlib.pyplot as plt
    _style()
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    y = np.arange(len(doc["concepts"]))
    ax.barh(y, doc["z"], color=SERIES[0], height=0.6)
    ax.set_yticks(y, doc["concepts"], fontsize=6)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("concept score $z_k$")
    ax.set_title(doc["title"], fontsize=7)
    _save(fig, "F6_worked_example")
    plt.close(fig)


def f7_concept_correlations():
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    _style()
    d = _csv("concept_corr")
    diag = _csv("concept_diagnostics")
    if d is None:
        return
    names = d["concept"].tolist()
    M = d[names].to_numpy(float)
    cmap = LinearSegmentedColormap.from_list("div", DIVERGING)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.6), gridspec_kw={"width_ratios": [3, 1.2]},
                                  constrained_layout=True)
    im = ax.imshow(M, cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=90)
    ax.set_yticks(range(len(names)), names)
    ax.grid(False)
    fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.02,
                 label="concept-concept Pearson r (train)")
    if diag is not None:
        r = diag["pointbiserial_r"].to_numpy(float)
        ax2.barh(range(len(r)), r, color=[DIVERGING[2] if v > 0 else DIVERGING[0] for v in r], height=0.6)
        ax2.set_ylim(len(r) - 0.5, -0.5)              # same row order as the heatmap
        ax2.set_yticks(range(len(r)), diag["concept"])
        ax2.axvline(0, color=MUTED, lw=0.8)
        ax2.set_xlabel("point-biserial r with label (train)")
    _save(fig, "F7_concept_correlations")
    plt.close(fig)


def all_figures():
    for f in (f2_membership_functions, f3_accuracy_vs_rules, f4_risk_coverage, f5_abstention_types,
              f7_concept_correlations):
        try:
            f()
        except Exception as e:  # noqa: BLE001
            print(f"[figure] {f.__name__} skipped: {type(e).__name__}: {e}")
