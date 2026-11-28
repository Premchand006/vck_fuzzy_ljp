"""M2 - normalisation and sentence segmentation (spec §7.2, §8.3)."""
from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd

HEADER_PATTERNS = [
    r"IN THE SUPREME COURT OF INDIA",
    r"\bREPORTABLE\b", r"\bNON-REPORTABLE\b",
    r"\bPage\s+\d+\s+of\s+\d+\b",
    r"^\s*\d+\s*$",
]
_HDR = re.compile("|".join(HEADER_PATTERNS), flags=re.MULTILINE)


def clean_text(t: str, fix_artifacts: bool = True) -> tuple[str, int]:
    t = unicodedata.normalize("NFKC", t or "")
    n0 = len(t)
    t = _HDR.sub(" ", t)
    t = re.sub(r"\s+", " ", t).strip()
    if fix_artifacts:
        t, _ = fix_ildc_artifacts(t)
    return t, n0 - len(t)


# ---------------------------------------------------------------------------------------------
# ILDC text artefacts (verified on the IL-TUR CJPE parquet, 20 Nov 2026; see docs/decisions.md).
# The first three characters of lowercase tokens "co?" were replaced by "company" (companyrt =
# cou+rt = court, companytention = con+tention, companypany = com+pany) and "no?" by "number"
# (numberice = not+ice, numbermal = nor+mal, numberreason = "no "+reason, "does number sit" = not).
# The third character is lost, so restoration picks the candidate that is most frequent among
# UNCORRUPTED tokens of the train split (capitalised forms such as "Court", "Could" survive).
# Negation is what an NLI verifier relies on, hence the fix. Deterministic, label-free, train-only
# statistics, applied identically to every split and every model.
# ---------------------------------------------------------------------------------------------
_AUX = (r"is|was|are|were|be|been|do|does|did|could|would|should|shall|will|may|might|must|can|"
        r"has|have|had|need|ought|than|whether|certainly|clearly|also|still|therefore|obviously|simply")
_RE_COMPANY = re.compile(r"\b([Cc])ompany([a-z]+)\b")
_RE_AUX_NUMBER = re.compile(rf"\b({_AUX})\s+number\b(?!\s+of\b)", re.IGNORECASE)
_RE_NUMBER_PREFIX = re.compile(r"\bnumber([a-z]+)\b")
_RE_WORD = re.compile(r"[A-Za-z]+")
_LETTERS = "abcdefghijklmnopqrstuvwxyz"
_FREQ: dict = {}


def build_word_freq(texts) -> dict:
    """Lower-cased word counts over tokens NOT produced by the corruption (train split only)."""
    from collections import Counter
    c = Counter()
    for t in texts:
        for w in _RE_WORD.findall(unicodedata.normalize("NFKC", t or "")):
            lw = w.lower()
            if (lw.startswith("company") and len(lw) > 7) or (lw.startswith("number") and len(lw) > 6):
                continue
            if lw in ("company", "number") and w[0].islower():
                continue          # lowercase standalone forms are ambiguous (real word or corruption)
            c[lw] += 1
    return dict(c)


def set_word_freq(freq: dict) -> None:
    global _FREQ
    _FREQ = freq


_VOCAB: set | None = None


def _vocab() -> set:
    """Fallback dictionary: whole lowercase words of the (cached) BERT WordPiece vocabulary."""
    global _VOCAB
    if _VOCAB is None:
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained("BAAI/bge-base-en-v1.5")
            _VOCAB = {w for w in tok.get_vocab() if w.isalpha() and w.islower() and len(w) > 2}
        except Exception:  # noqa: BLE001
            _VOCAB = set()
    return _VOCAB


def _best(cands):
    """1st choice: most frequent candidate attested (>= 3x) uncorrupted in train. 2nd: a unique
    candidate in the English word list (ambiguous dictionary-only matches are left unchanged)."""
    scored = [(_FREQ.get(c, 0), c) for c in cands]
    scored = [s for s in scored if s[0] >= 3]
    if scored:
        return max(scored)[1]
    in_vocab = [c for c in cands if c in _vocab()]
    return in_vocab[0] if len(in_vocab) == 1 else None


def _restore_company(m: re.Match) -> str:
    c0, x = m.group(1), m.group(2)
    best = _best([f"co{l}{x}" for l in _LETTERS] + [f"co{x}"])
    return (c0 + best[1:]) if best else m.group(0)


def _restore_number_prefix(m: re.Match) -> str:
    x = m.group(1)
    word = _best([f"no{l}{x}" for l in _LETTERS] + [f"no{x}"])
    if word:
        return word
    return ("no " + x) if _FREQ.get(x, 0) > 0 else m.group(0)


ARTIFACT_COUNTS = {"company_prefix": 0, "aux_number_to_not": 0, "number_prefix": 0}


def fix_ildc_artifacts(t: str) -> tuple[str, dict]:
    if not _FREQ:
        return t, {}
    t, n1 = _RE_COMPANY.subn(_restore_company, t)
    t, n2 = _RE_AUX_NUMBER.subn(lambda m: m.group(1) + " not", t)
    t, n3 = _RE_NUMBER_PREFIX.subn(_restore_number_prefix, t)
    # n1/n3 count candidate matches (a match left unchanged is still counted)
    for k, v in zip(ARTIFACT_COUNTS, (n1, n2, n3)):
        ARTIFACT_COUNTS[k] += v
    return t, {"company_prefix": n1, "aux_number_to_not": n2, "number_prefix": n3}


_nlp = None


def get_nlp(abbreviations):
    """spaCy blank English + rule sentencizer; legal abbreviations are protected by masking."""
    global _nlp
    if _nlp is None:
        import spacy
        _nlp = spacy.blank("en")
        _nlp.add_pipe("sentencizer")
        _nlp.max_length = 5_000_000
    return _nlp


def _mask_abbrev(text: str, abbreviations) -> str:
    # replace the period of a protected abbreviation with a placeholder that does not end a sentence
    for a in sorted(abbreviations, key=len, reverse=True):
        pat = r"(?<![A-Za-z])" + re.escape(a)
        text = re.sub(pat, a.replace(".", "․"), text)  # one-dot leader
    return text


def split_sentences(text: str, abbreviations, min_tokens: int = 4, max_sentences: int = 600):
    nlp = get_nlp(abbreviations)
    masked = _mask_abbrev(text, abbreviations)
    doc = nlp(masked)
    sents = []
    for s in doc.sents:
        st = s.text.replace("․", ".").strip()
        if len(st.split()) >= min_tokens:
            sents.append((st, s.start_char))
    truncated = len(sents) > max_sentences
    return sents[:max_sentences], truncated


def sentences_frame(df: pd.DataFrame, abbreviations, min_tokens, max_sentences):
    rows, stats, cleaned = [], [], []
    for doc_id, text in zip(df["doc_id"], df["text"]):
        t, removed = clean_text(text)
        cleaned.append(t)
        sents, trunc = split_sentences(t, abbreviations, min_tokens, max_sentences)
        n = len(sents)
        for i, (s, cs) in enumerate(sents):
            rows.append((doc_id, i, s, cs, i / (n - 1) if n > 1 else 0.0))
        stats.append({"doc_id": doc_id, "n_chars": len(t), "n_words": len(t.split()), "n_sents": n,
                      "truncated": trunc, "chars_removed": removed})
    S = pd.DataFrame(rows, columns=["doc_id", "sent_id", "text", "char_start", "rel_pos"])
    st = pd.DataFrame(stats)
    st["clean_text"] = cleaned
    return S, st
