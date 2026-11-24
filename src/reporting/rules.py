"""Human-readable rule export for an FDTClassifier (maps local feature positions to concept names)."""
from __future__ import annotations

from ..concepts.inventory import load_concepts


def names_and_labels(model):
    concepts = load_concepts()
    feats = model.features if model.features is not None else list(range(len(concepts)))
    names = [f"{concepts[j].id} {concepts[j].name}" for j in feats]
    labels = [model.fuzzifier_.term_labels(p) for p in range(len(feats))]
    return names, labels, feats


def export_rules(model, out_path) -> str:
    names, labels, _ = names_and_labels(model)
    txt = model.tree_.export_text(names, labels)
    comp = model.tree_.complexity()
    header = (f"# FDT rule base: {comp['n_rules']} rules, mean length {comp['mean_rule_len']:.2f}, "
              f"{comp['n_concepts_used']} concepts used\n")
    out_path.write_text(header + txt + "\n", encoding="utf-8")
    return txt
