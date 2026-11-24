"""M4b (OPTIONAL, cut-list item 1; run only after the main results are frozen, on a >=24 GB GPU).

An instruction-tuned LLM scores all K concepts of a document from the Tier-1 retrieved
sentences (top-5 per concept) and returns JSON {"C01": {"score": float, "evidence_id": int}, ...}.
Temperature 0; one retry on parse failure, then fall back to the Tier-1 value.
Writes features/concepts_tier2_{split}.parquet (same layout as tier1) and the parse-failure rate.

  python -m src.concepts.score_tier2_llm --split train --model Qwen/Qwen2.5-7B-Instruct
"""
from __future__ import annotations

import argparse
import json
import re

import numpy as np
import pandas as pd

from ..data.features import doc_order
from ..utils.io import path, save_results
from .inventory import load_concepts
from .score_tier1 import load_pairs

PROMPT = """You are a legal analyst reading excerpts of an Indian Supreme Court judgment.
For each concept below, rate from 0 to 1 how strongly the excerpts support the statement,
and give the id of the most supportive excerpt (or -1). Answer ONLY with a JSON object of the form
{{"C01": {{"score": 0.0, "evidence_id": -1}}, ...}}.

{blocks}
"""


def build_prompt(concepts, doc_pairs, sents):
    blocks = []
    for k, c in enumerate(concepts):
        p = doc_pairs[(doc_pairs["k"] == k) & (doc_pairs["rank_full"] >= 0) & (doc_pairs["rank_full"] < 5)]
        ex = "\n".join(f"  [{int(s)}] {sents.get(int(s), '')[:400]}" for s in p.sort_values("rank_full")["sent_id"])
        blocks.append(f"{c.id}: {c.hypothesis}\n{ex}")
    return PROMPT.format(blocks="\n\n".join(blocks))


def parse(txt, concepts):
    m = re.search(r"\{.*\}", txt, flags=re.S)
    d = json.loads(m.group(0))
    out = {}
    for c in concepts:
        v = d[c.id]
        out[c.id] = (float(np.clip(float(v["score"]), 0, 1)), int(v.get("evidence_id", -1)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="auto")
    concepts = load_concepts()
    pairs = load_pairs(a.split)
    S = pd.read_parquet(path("data/processed", f"{a.split}_sentences.parquet"))
    t1 = pd.read_parquet(path("features", f"concepts_tier1_{a.split}.parquet")).set_index("doc_id")
    ids = doc_order(a.split)[: a.limit]
    rows, fails = [], 0
    for d in ids:
        sents = dict(zip(S[S["doc_id"] == d]["sent_id"], S[S["doc_id"] == d]["text"]))
        msgs = [{"role": "user", "content": build_prompt(concepts, pairs[pairs["doc_id"] == d], sents)}]
        inp = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
        res = None
        for _ in range(2):
            out = model.generate(inp, max_new_tokens=600, do_sample=False)
            try:
                res = parse(tok.decode(out[0, inp.shape[1]:], skip_special_tokens=True), concepts)
                break
            except Exception:  # noqa: BLE001
                continue
        row = {"doc_id": d}
        if res is None:
            fails += 1
        for c in concepts:
            z, ev = res[c.id] if res else (t1.loc[d, c.id], int(t1.loc[d, f"ev_{c.id}"]))
            row[c.id], row[f"ev_{c.id}"] = z, ev
        rows.append(row)
    pd.DataFrame(rows).to_parquet(path("features", f"concepts_tier2_{a.split}.parquet"), index=False)
    save_results(pd.DataFrame([{"split": a.split, "n": len(ids), "parse_fail_rate": fails / max(len(ids), 1)}]),
                 f"tier2_parse_{a.split}")


if __name__ == "__main__":
    main()
