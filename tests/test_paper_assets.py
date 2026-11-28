"""Paper-asset integrity: numbers.tex has no duplicate macros, and every result macro the paper
uses is generated (number-provenance rule). Skipped until scripts/12 has produced numbers.tex."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NUMBERS = ROOT / "paper" / "numbers.tex"
MAIN = ROOT / "paper" / "main.tex"
LATEX = {"IfFileExists", "IEEEauthorblockN", "IEEEauthorblockA", "IEEEkeywords", "TODO", "Delta"}


def _defined():
    return re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", NUMBERS.read_text(encoding="utf-8"))


@pytest.mark.skipif(not NUMBERS.exists(), reason="paper/numbers.tex not generated yet")
def test_no_duplicate_macros():
    names = _defined()
    dups = sorted({n for n in names if names.count(n) > 1})
    assert not dups, dups


@pytest.mark.skipif(not NUMBERS.exists(), reason="paper/numbers.tex not generated yet")
def test_result_macros_in_paper_are_generated():
    body = re.sub(r"(?<!\\)%.*", "", MAIN.read_text(encoding="utf-8"))
    body = body.replace("\\\\", " ")                      # line breaks, not macros
    own = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", body))
    used = {m for m in re.findall(r"\\([A-Z][A-Za-z]*)", body)}   # result macros start upper-case
    missing = sorted(used - set(_defined()) - own - LATEX)
    assert not missing, missing


def test_posthoc_scripts_never_overwrite_registered_outputs():
    src = (ROOT / "scripts" / "13_posthoc.py").read_text(encoding="utf-8")
    written = set(re.findall(r"save_results\([^,]+,\s*\"([^\"]+)\"\)", src))
    assert written and all(w.startswith("posthoc_") for w in written), written
