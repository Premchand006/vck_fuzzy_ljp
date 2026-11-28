"""B9 InLegalBERT fine-tuning (GPU). Last 512 tokens (truncation_side='left'), best epoch by dev
macro-F1. Writes predicted probabilities for dev/test/expert to
features/inlegalbert/seed{S}_{split}.parquet (doc_id, p0, p1[, p1_mc_mean, p1_mc_std]).
Test LABELS are never read here: only test texts are scored.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.features import load_texts
from ..data.labels import get_labels
from ..eval.metrics import macro_f1
from ..utils.io import load_yaml, path, save_json
from ..utils.seed import set_seed
from ..utils.weights import class_weight_mode, class_weights


class _DS:
    def __init__(self, enc, labels=None):
        self.enc, self.labels = enc, labels

    def __len__(self):
        return len(self.enc["input_ids"])

    def __getitem__(self, i):
        import torch
        item = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(int(self.labels[i]))
        return item


def _tokenize(tok, texts, max_length):
    return tok(texts, truncation=True, max_length=max_length, padding="max_length")


def _predict(model, ds, batch, device, mc_passes=0):
    import torch
    from torch.utils.data import DataLoader
    dl = DataLoader(ds, batch_size=batch)
    model.eval()
    probs = []
    with torch.inference_mode():
        for b in dl:
            b = {k: v.to(device) for k, v in b.items() if k != "labels"}
            probs.append(torch.softmax(model(**b).logits.float(), -1).cpu().numpy())
    P = np.concatenate(probs)
    mc = None
    if mc_passes:
        model.train()                                    # enable dropout
        runs = []
        with torch.no_grad():
            for _ in range(mc_passes):
                r = []
                for b in dl:
                    b = {k: v.to(device) for k, v in b.items() if k != "labels"}
                    r.append(torch.softmax(model(**b).logits.float(), -1)[:, 1].cpu().numpy())
                runs.append(np.concatenate(r))
        model.eval()
        mc = np.stack(runs)
    return P, mc


def _save_state(ckpt, model, opt, sch, scaler, gen, ep, best, hist, resumed):
    """Epoch-level checkpoint (atomic: write to .tmp, then rename), so a Colab disconnect loses at most one epoch."""
    import os
    import random

    import torch
    state = {"model": model.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(),
             "scaler": scaler.state_dict(), "gen": gen.get_state(), "cpu_rng": torch.get_rng_state(),
             "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
             "np_rng": np.random.get_state(), "py_rng": random.getstate(),
             "epoch": ep, "best": best, "hist": hist, "resumed": resumed}
    tmp = ckpt / "state.pt.tmp"
    torch.save(state, tmp)
    os.replace(tmp, ckpt / "state.pt")


def _load_state(ckpt, model, opt, sch, scaler, gen):
    import random

    import torch
    s = torch.load(ckpt / "state.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(s["model"])
    opt.load_state_dict(s["opt"])
    sch.load_state_dict(s["sch"])
    scaler.load_state_dict(s["scaler"])
    gen.set_state(s["gen"])
    torch.set_rng_state(s["cpu_rng"])
    if s["cuda_rng"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda_rng"])
    np.random.set_state(s["np_rng"])
    random.setstate(s["py_rng"])
    return s["epoch"], tuple(s["best"]), s["hist"], s["resumed"]


def train_seed(seed: int, mc_dropout: bool = True, limit: int | None = None, epochs: int | None = None,
               tag: str = "inlegalbert", ckpt_dir: str | None = None) -> dict:
    """epochs/tag: POST-HOC override (docs/decisions.md). A non-default tag writes to
    features/<tag>/ and models/<tag>/, so the registered B9 outputs are never overwritten.
    ckpt_dir: optional folder (e.g. on Google Drive) for an epoch-level checkpoint and the best-epoch model;
    if it already holds a checkpoint, training resumes after the last completed epoch. Engineering only:
    the estimator (data, schedule, best-epoch-on-dev rule) is unchanged."""
    import shutil
    from pathlib import Path

    import torch
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              get_linear_schedule_with_warmup)
    c = dict(load_yaml("inlegalbert.yaml"))
    if epochs:
        c["epochs"] = int(epochs)
    set_seed(seed, deterministic_torch=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(c["model"])
    tok.truncation_side = c["truncation_side"]
    data = {}
    for split in ("train", "dev", "test", "expert"):
        try:
            ids, texts = load_texts(split)
        except FileNotFoundError:
            continue
        if limit:
            ids, texts = ids[:limit], texts[:limit]
        labels = get_labels(split, ids) if split in ("train", "dev") else None
        data[split] = (ids, _DS(_tokenize(tok, texts, c["max_length"]), labels), labels)

    model = AutoModelForSequenceClassification.from_pretrained(c["model"], num_labels=2).to(device)
    from torch.utils.data import DataLoader
    gen = torch.Generator().manual_seed(seed)
    dl = DataLoader(data["train"][1], batch_size=c["per_device_batch"], shuffle=True, generator=gen)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    total = len(dl) * c["epochs"] // c["grad_accum"]
    sch = get_linear_schedule_with_warmup(opt, int(c["warmup_ratio"] * total), total)
    # class-weighted cross-entropy (train labels only), same rule as every other model
    cw = torch.tensor(class_weights(data["train"][2], class_weight_mode()), dtype=torch.float32, device=device)
    scaler = torch.cuda.amp.GradScaler(enabled=c["fp16"] and device == "cuda")
    best = (-1.0, None)
    hist = []
    resumed = []
    start = 0
    out_dir = path("models", tag, f"seed{seed}", "x").parent
    ckpt = None
    if ckpt_dir:
        ckpt = Path(ckpt_dir)
        ckpt.mkdir(parents=True, exist_ok=True)
        out_dir = ckpt / "best"                          # best-epoch model must survive a disconnect too
        if (ckpt / "state.pt").exists():
            start, best, hist, resumed = _load_state(ckpt, model, opt, sch, scaler, gen)
            resumed = resumed + [start]
            print(f"seed {seed}: resuming after epoch {start} (best so far: epoch {best[1]}, F1 {best[0]:.4f})",
                  flush=True)
    for ep in range(start, c["epochs"]):
        model.train()
        for step, b in enumerate(dl):
            b = {k: v.to(device) for k, v in b.items()}
            with torch.autocast(device_type="cuda", enabled=c["fp16"] and device == "cuda"):
                labels = b.pop("labels")
                logits = model(**b).logits.float()
                loss = torch.nn.functional.cross_entropy(logits, labels, weight=cw) / c["grad_accum"]
            scaler.scale(loss).backward()
            if (step + 1) % c["grad_accum"] == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                sch.step()
        Pdv, _ = _predict(model, data["dev"][1], 32, device)
        f = macro_f1(data["dev"][2], Pdv.argmax(1))
        hist.append({"epoch": ep + 1, "dev_macro_f1": f})
        print(f"seed {seed} epoch {ep + 1}: dev macro-F1 {f:.4f}", flush=True)
        if f > best[0]:
            best = (f, ep + 1)
            if ckpt is None:
                model.save_pretrained(out_dir)
                tok.save_pretrained(out_dir)
            else:                                        # atomic swap, so 'best' is never half-written
                tmp = ckpt / "best.tmp"
                shutil.rmtree(tmp, ignore_errors=True)
                model.save_pretrained(tmp)
                tok.save_pretrained(tmp)
                shutil.rmtree(out_dir, ignore_errors=True)
                tmp.rename(out_dir)
        if ckpt is not None:
            _save_state(ckpt, model, opt, sch, scaler, gen, ep + 1, best, hist, resumed)
    if best[1] is None:
        raise RuntimeError("no epoch was trained (checkpoint already complete but no best model?)")
    model = AutoModelForSequenceClassification.from_pretrained(out_dir).to(device)
    for split, (ids, ds, _) in data.items():
        if split == "train":
            continue
        P, mc = _predict(model, ds, 32, device, c["mc_dropout_passes"] if mc_dropout else 0)
        df = pd.DataFrame({"doc_id": ids, "p0": P[:, 0], "p1": P[:, 1]})
        if mc is not None:
            df["p1_mc_mean"], df["p1_mc_std"] = mc.mean(0), mc.std(0)
        df.to_parquet(path("features", tag, f"seed{seed}_{split}.parquet"), index=False)
    meta = {"seed": seed, "tag": tag, "epochs": c["epochs"], "best_epoch": best[1], "best_dev_macro_f1": best[0],
            "history": hist, "resumed_after_epochs": resumed}
    save_json(meta, path("features", tag, f"seed{seed}_meta.json"))
    return meta
