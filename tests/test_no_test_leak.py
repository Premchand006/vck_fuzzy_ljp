"""Static check: only scripts 09-13 may unlock test/expert labels; nothing else may read the
raw label files directly."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ALLOWED = {"09_final_eval.py", "10_leakage_audit.py", "11_alignment.py", "12_make_paper_assets.py",
           "13_posthoc.py"}   # 13: post-hoc analyses after the single test run (docs/decisions.md)


def _py_files():
    return [p for p in list((ROOT / "src").rglob("*.py")) + list((ROOT / "scripts").glob("*.py"))
            if ".venv" not in p.parts]


def test_no_test_leak():
    offenders = []
    for p in _py_files():
        txt = p.read_text(encoding="utf-8")
        if re.search(r"enable_test_access\(", txt) and p.name not in ALLOWED and p.name != "labels.py":
            offenders.append(p.name)
        if re.search(r"(test|expert)_labels\.parquet", txt) and p.name not in ("labels.py",):
            offenders.append(p.name + " (direct label file access)")
        if re.search(r"""get_labels\(\s*["'](test|expert)["']""", txt) and p.name not in ALLOWED:
            offenders.append(p.name + " (get_labels on test/expert)")
    assert not offenders, offenders


def test_labels_locked_by_default(tmp_path, monkeypatch):
    from src.data import labels
    labels._TEST_ACCESS["enabled"] = False
    with pytest.raises(PermissionError):
        labels.get_labels("test")
    with pytest.raises(PermissionError):
        labels.get_labels("expert")
