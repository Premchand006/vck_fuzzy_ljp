"""M11 - alignment of rule-evidence sentences with ILDC_expert salient sentences (spec §6.9).

The structure of the expert fields is resolved at run time (U3): each expert_* cell may be a
string of sentences, a list/array of sentences, or a dict/JSON of rank -> sentence(s). All
strings found are split into sentences and pooled into X_d.
"""
from __future__ import annotations

import json
import re

import numpy as np

_PUNCT = re.compile(r"[^\w\s]")


def tokens(s: str) -> list[str]:
    return _PUNCT.sub(" ", s.lower()).split()


def token_f1(a: str, b: str) -> float:
    ta, tb = tokens(a), tokens(b)
    if not ta or not tb:
        return 0.0
    from collections import Counter
    common = sum((Counter(ta) & Counter(tb)).values())
    if common == 0:
        return 0.0
    p, r = common / len(ta), common / len(tb)
    return 2 * p * r / (p + r)


def _collect_strings(v) -> list[str]:
    if v is None:
        return []
    if isinstance(v, float) and np.isnan(v):
        return []
    if isinstance(v, str):
        s = v.strip()
        if s.startswith(("{", "[")):
            try:
                return _collect_strings(json.loads(s))
            except Exception:  # noqa: BLE001
                pass
        return [s] if s else []
    if isinstance(v, dict):
        # ILDC_expert cells look like {'label': 0/1, 'rank1': [...sentences], 'rank2': [...], ...}
        # (verified 20 Nov 2026, U3). 'label' is that expert's own outcome call, NOT a sentence.
        keys = [k for k in v if str(k).lower().startswith("rank")] or \
               [k for k in v if str(k).lower() != "label"]
        return [x for k in keys for x in _collect_strings(v[k])]
    if isinstance(v, (list, tuple, np.ndarray)):
        return [x for val in v for x in _collect_strings(val)]
    return [str(v)]


def expert_sentences(row, expert_cols, splitter) -> list[str]:
    out = []
    for c in expert_cols:
        for s in _collect_strings(row[c]):
            out.extend(splitter(s))
    seen, uniq = set(), []
    for s in out:
        k = " ".join(tokens(s))
        if k and k not in seen:
            seen.add(k)
            uniq.append(s)
    return uniq


def precision(E: list[str], X: list[str], thr: float = 0.5) -> float:
    if not E:
        return float("nan")
    return float(np.mean([any(token_f1(s, x) >= thr for x in X) for s in E]))


def doc_metrics(E, X, thr=0.5) -> tuple[float, float]:
    p = precision(E, X, thr)
    return p, float(p > 0) if not np.isnan(p) else float("nan")
