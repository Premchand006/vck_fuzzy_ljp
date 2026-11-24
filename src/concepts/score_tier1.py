"""M4 - Tier-1 concept scoring: retrieve (sentence encoder) then verify (NLI), spec §6.2.

One pass per split computes retrieval for three position variants (full / first half /
second half, for the position leakage audit) and runs NLI once on the union of the
selected (sentence, concept) pairs. Per-pair signed support a_ik is stored, so the concept
vectors for any variant, retrieval depth m <= m_max and aggregator (max / smooth-mean) are
derived later without re-running models (ablations A8, A12, E4).

Resume-safe: work is checkpointed in chunks of `checkpoint_every` documents.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..utils.io import cfg, path
from .inventory import concepts_sha, load_concepts

VARIANTS = ("full", "first", "second")


class NLIScorer:
    def __init__(self, name: str, max_length: int = 256, batch: int = 64, device: str | None = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).to(self.device).eval()
        if self.device == "cuda":
            self.model.half()
        l2i = {k.lower(): v for k, v in self.model.config.label2id.items()}
        self.ENT = next(v for k, v in l2i.items() if k.startswith("entail"))
        self.CON = next(v for k, v in l2i.items() if k.startswith("contra"))
        self.max_length, self.batch = max_length, batch

    def signed_support(self, premises: list[str], hypotheses: list[str]) -> np.ndarray:
        """a = p(entail) - p(contradict) for each pair; batched in length order."""
        order = np.argsort([len(p) for p in premises])
        out = np.empty(len(premises), dtype=np.float32)
        torch = self.torch
        with torch.inference_mode():
            for s in range(0, len(order), self.batch):
                idx = order[s:s + self.batch]
                enc = self.tok([premises[i] for i in idx], [hypotheses[i] for i in idx],
                               truncation="only_first", max_length=self.max_length,
                               padding=True, return_tensors="pt").to(self.device)
                pr = torch.softmax(self.model(**enc).logits.float(), -1).cpu().numpy()
                out[idx] = pr[:, self.ENT] - pr[:, self.CON]
        return out

    def sanity(self) -> float:
        a = self.signed_support(["The State of Punjab filed this appeal against the acquittal."],
                                ["The State or a government authority is the appellant."])
        return float(a[0])


class Encoder:
    def __init__(self, name: str, query_prefix: str = "", batch: int = 128, device=None, max_length: int = 256):
        import torch
        from sentence_transformers import SentenceTransformer
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.m = SentenceTransformer(name, device=self.device)
        self.m.max_seq_length = max_length
        self.prefix, self.batch = query_prefix, batch

    def encode(self, texts, is_query=False):
        if is_query and self.prefix:
            texts = [self.prefix + t for t in texts]
        return self.m.encode(texts, batch_size=self.batch, normalize_embeddings=True,
                             convert_to_numpy=True, show_progress_bar=False).astype(np.float32)


def _top(R: np.ndarray, mask: np.ndarray, m: int) -> list[np.ndarray]:
    """per concept: indices of the top-m sentences inside mask (descending similarity)."""
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return [np.array([], int)] * R.shape[1]
    sub = R[idx]
    order = np.argsort(-sub, axis=0, kind="stable")[:m]
    return [idx[order[:, k]] for k in range(R.shape[1])]


def score_split(split: str, m_max: int | None = None, limit: int | None = None) -> Path:
    c = cfg()["concepts"]
    m_max = m_max or c["m_max"]
    concepts = load_concepts()
    K = len(concepts)
    sents = pd.read_parquet(path("data/processed", f"{split}_sentences.parquet"))
    doc_ids = list(dict.fromkeys(sents["doc_id"]))
    if limit:
        doc_ids = doc_ids[:limit]
    groups = {d: g for d, g in sents.groupby("doc_id", sort=False)}
    ck_dir = path("features", "pairs", split, "x").parent
    ck_dir.mkdir(parents=True, exist_ok=True)

    enc = Encoder(c["encoder"], c.get("encoder_query_prefix", ""), c["enc_batch"],
                  max_length=c.get("encoder_max_length", 256))
    nli = NLIScorer(c["nli"], c["nli_max_length"], c["nli_batch"])
    s = nli.sanity()
    print(f"[nli] label ids entail={nli.ENT} contra={nli.CON}; sanity a={s:+.3f} (must be > 0)")
    if s <= 0:
        raise RuntimeError("NLI sanity pair is not entailed: entailment/contradiction indices are probably "
                           "swapped for this checkpoint (check model.config.id2label).")
    Q = enc.encode([k.query for k in concepts], is_query=True)
    hyps = [k.hypothesis for k in concepts]

    step = c["checkpoint_every"]
    sig = f"{c['encoder']}|{c['nli']}|m{m_max}|len{c.get('encoder_max_length', 256)}|{concepts_sha()[:12]}"
    for start in range(0, len(doc_ids), step):
        ck = ck_dir / f"chunk_{start:06d}.parquet"
        chunk = doc_ids[start:start + step]
        if ck.exists():
            # reuse only if the checkpoint covers exactly these documents with the same settings
            # (a --limit pilot writes a partial chunk 0; changed concepts/models must be rescored)
            old = pd.read_parquet(ck, columns=["doc_id"])
            meta = ck.with_suffix(".sig")
            same_sig = meta.exists() and meta.read_text() == sig
            if same_sig and set(old["doc_id"]) == {d for d in chunk if d in groups}:
                continue
            print(f"[{split}] recomputing {ck.name} (partial pilot chunk or changed settings)")
        t0 = time.time()
        rows = []
        prem, hyp, owner = [], [], []
        for j, d in enumerate(chunk):
            if j and j % 100 == 0:
                el = time.time() - t0
                print(f"[{split}]   retrieval {start + j}/{len(doc_ids)} docs ({el / 60:.1f} min into this chunk)",
                      flush=True)
            g = groups.get(d)
            if g is None or len(g) == 0:
                continue
            texts = g["text"].tolist()
            E = enc.encode(texts)
            R = E @ Q.T                                             # n x K
            rel = g["rel_pos"].to_numpy()
            masks = {"full": np.ones(len(texts), bool), "first": rel < 0.5, "second": rel >= 0.5}
            ranks: dict[tuple[int, int], dict] = {}
            for v, msk in masks.items():
                for k, top in enumerate(_top(R, msk, m_max)):
                    for r, i in enumerate(top):
                        ranks.setdefault((k, int(i)), {})[v] = r
            for (k, i), rk in ranks.items():
                prem.append(texts[i])
                hyp.append(hyps[k])
                owner.append((d, k, int(g["sent_id"].iloc[i]), float(R[i, k]),
                              rk.get("full", -1), rk.get("first", -1), rk.get("second", -1)))
        print(f"[{split}]   retrieval done ({(time.time() - t0) / 60:.1f} min); NLI on {len(prem)} pairs ...", flush=True)
        a = nli.signed_support(prem, hyp) if prem else np.array([])
        df = pd.DataFrame(owner, columns=["doc_id", "k", "sent_id", "sim", "rank_full", "rank_first",
                                          "rank_second"])
        df["a"] = a
        df.to_parquet(ck, index=False)
        ck.with_suffix(".sig").write_text(sig)
        dt = time.time() - t0
        rate = len(chunk) / max(dt, 1e-9) * 60
        left = len(doc_ids) - (start + len(chunk))
        print(f"[{split}] docs {start}-{start + len(chunk)} / {len(doc_ids)}: {len(df)} pairs, "
              f"{dt / 60:.1f} min ({rate:.1f} docs/min); ETA for the rest of '{split}': "
              f"{left / max(rate, 1e-9) / 60:.1f} h", flush=True)
    return ck_dir


def load_pairs(split: str) -> pd.DataFrame:
    files = sorted(path("features", "pairs", split, "x").parent.glob("chunk_*.parquet"))
    if not files:
        raise FileNotFoundError(f"no concept pairs for {split}; run scripts/03_score_concepts.py")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def build_concept_matrix(pairs: pd.DataFrame, doc_ids, K: int, variant: str = "full", m: int = 5,
                         aggregator: str = "max", tau: float = 0.2):
    """z (n x K) in [0,1] and evidence sentence ids (n x K) from stored pairs."""
    col = f"rank_{variant}"
    p = pairs[(pairs[col] >= 0) & (pairs[col] < m)]
    doc_index = {d: i for i, d in enumerate(doc_ids)}
    Z = np.full((len(doc_ids), K), 0.5 * (1 + -1.0))   # no sentence -> a = -1 -> z = 0
    EV = np.full((len(doc_ids), K), -1, dtype=int)
    if aggregator == "max":
        best = p.sort_values(["doc_id", "k", "a", "sent_id"], ascending=[True, True, False, True]) \
                .drop_duplicates(["doc_id", "k"])
        for d, k, a, sid in zip(best["doc_id"], best["k"], best["a"], best["sent_id"]):
            if d in doc_index:
                Z[doc_index[d], k] = 0.5 * (1 + a)
                EV[doc_index[d], k] = sid
    else:
        g = p.groupby(["doc_id", "k"])
        for (d, k), grp in g:
            if d not in doc_index:
                continue
            a = grp["a"].to_numpy()
            sm = tau * np.log(np.mean(np.exp(a / tau)))
            Z[doc_index[d], k] = 0.5 * (1 + np.clip(sm, -1, 1))
            EV[doc_index[d], k] = int(grp["sent_id"].iloc[int(np.argmax(a))])
    return np.clip(Z, 0, 1), EV


def write_features(split: str, doc_ids, K: int, names) -> None:
    pairs = load_pairs(split)
    c = cfg()["concepts"]
    for variant in VARIANTS:
        Z, EV = build_concept_matrix(pairs, doc_ids, K, variant, c["m"])
        df = pd.DataFrame(Z, columns=names)
        df.insert(0, "doc_id", list(doc_ids))
        for k, n in enumerate(names):
            df[f"ev_{n}"] = EV[:, k]
        suffix = "" if variant == "full" else f"_{variant}"
        df.to_parquet(path("features", f"concepts_tier1{suffix}_{split}.parquet"), index=False)
