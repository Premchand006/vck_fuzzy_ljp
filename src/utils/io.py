"""Paths, config loading and provenance-stamped result writing.

Smoke mode (env VCK_SMOKE=1) redirects every artefact directory under ``smoke/`` so that
smoke runs can never overwrite real results.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import subprocess
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]


def is_smoke() -> bool:
    return os.environ.get("VCK_SMOKE", "0") == "1"


def out_root() -> Path:
    if os.environ.get("VCK_OUT"):            # plumbing tests: redirect EVERYTHING (incl. raw data)
        return Path(os.environ["VCK_OUT"])
    return ROOT / "smoke" if is_smoke() else ROOT


def path(kind: str, *parts: str) -> Path:
    """kind in {data/raw, data/processed, features, models, results, figures, paper/tables}."""
    # configs and raw data are shared; everything else (incl. docs/ written by scripts) is redirected
    # under smoke/ in smoke mode so a smoke run can never overwrite real artefacts.
    shared = kind == "configs" or (kind == "data/raw" and not os.environ.get("VCK_OUT"))
    base = ROOT if shared else out_root()
    p = base / kind / Path(*parts) if parts else base / kind
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def load_yaml(name: str) -> dict:
    with open(ROOT / "configs" / name, encoding="utf-8") as f:
        return yaml.safe_load(f)


def cfg() -> dict:
    return load_yaml("base.yaml")


def file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def config_hash() -> str:
    h = hashlib.sha256()
    for p in sorted((ROOT / "configs").glob("*.yaml")):
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, timeout=10)
        c = out.stdout.strip()
        if not c:
            return "uncommitted"
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return c + ("-dirty" if dirty else "")
    except Exception:
        return "no-git"


def data_revision() -> str:
    p = path("data/raw", "REVISION")
    return p.read_text().strip() if p.exists() else "unknown"


def provenance() -> dict:
    return {
        "git_commit": git_commit(),
        "config_hash": config_hash(),
        "concepts_sha": file_sha256(ROOT / "configs" / "concepts.yaml")[:12],
        "data_revision": data_revision()[:12],
        "smoke": int(is_smoke()),
        "timestamp": _dt.datetime.now().isoformat(timespec="seconds"),
    }


def save_results(df: pd.DataFrame, name: str) -> Path:
    """Every number in the paper lives in a CSV written by this function."""
    df = df.copy()
    for k, v in provenance().items():
        df[k] = v
    p = path("results", name if name.endswith(".csv") else name + ".csv")
    df.to_csv(p, index=False)
    print(f"[results] wrote {p.relative_to(out_root())} ({len(df)} rows)")
    return p


def save_json(obj, p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def load_json(p: Path):
    with open(p, encoding="utf-8") as f:
        return json.load(f)
