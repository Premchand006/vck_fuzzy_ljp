"""Cross-platform task runner (Windows has no `make`). Usage:  python run.py <task> [...]

Tasks
  env              print library versions / accelerator (M0 verify)
  test             run the unit tests
  data             01 download + 02 preprocess
  pilot            03 concept scoring on 300 train docs + spot-check sheet (Day-3 pilot)
  features         03 concept scoring on all splits (long on CPU; resumable)
  freeze-concepts  write docs/concepts.sha256 (do this before 08/09)
  train            04 fuzzifiers + diagnostics, 05 FDT grid, 06 baselines
  bert             07 InLegalBERT (GPU; prefer notebooks/colab_gpu_stages.ipynb)
  select           08 dev selection + freeze (add --cv for 5x2cv)
  eval             09 final test evaluation (ONCE), 10 leakage, 11 alignment
  assets           12 tables, figures, numbers.tex, examples
  posthoc          13 post-hoc analyses P1-P9 (plan in docs/decisions.md), then 12
  paper            compile paper/main.pdf (needs a LaTeX install, e.g. MiKTeX)
  reproduce        train -> select -> assets (re-uses existing features; eval lock respected)
  smoke            full pipeline on 200/100/100 docs under smoke/ (needs data downloaded)
  pack-colab       zip code + processed data (NO test labels) for the Colab GPU notebook
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Always run the stages with the project venv, even if run.py itself was started with another Python
# (e.g. a plain `python run.py ...` in a terminal where .venv is not activated).
_VENV_PY = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
PY = str(_VENV_PY) if _VENV_PY.exists() else sys.executable


def sh(*args, env=None):
    print(">>", " ".join(map(str, args)), flush=True)
    r = subprocess.run([PY, *map(str, args)], cwd=ROOT, env=env)
    if r.returncode:
        sys.exit(r.returncode)


def S(n):
    return ROOT / "scripts" / n


TASKS = {
    "env": lambda a: sh("-m", "src.utils.check_env"),
    "test": lambda a: sh("-m", "pytest", "-q", "tests"),
    "data": lambda a: (sh(S("01_download.py")), sh(S("02_preprocess.py"))),
    "pilot": lambda a: sh(S("03_score_concepts.py"), "--splits", "train", "--limit", "300"),
    "features": lambda a: sh(S("03_score_concepts.py"), *a),
    "freeze-concepts": lambda a: sh("-c", "from src.concepts.inventory import freeze; print('frozen', freeze())"),
    "train": lambda a: (sh(S("04_fit_fuzzifiers.py")), sh(S("05_train_fdt.py")), sh(S("06_train_baselines.py"), *a)),
    "bert": lambda a: sh(S("07_train_inlegalbert.py"), *a),
    "select": lambda a: sh(S("08_dev_selection.py"), *a),
    "eval": lambda a: (sh(S("09_final_eval.py"), *a), sh(S("10_leakage_audit.py")), sh(S("11_alignment.py"))),
    "assets": lambda a: sh(S("12_make_paper_assets.py")),
    "posthoc": lambda a: (sh(S("13_posthoc.py")), sh(S("12_make_paper_assets.py"))),
}


def paper(_):
    d = ROOT / "paper"
    for cmd in (["pdflatex", "-interaction=nonstopmode", "main.tex"], ["bibtex", "main"],
                ["pdflatex", "-interaction=nonstopmode", "main.tex"], ["pdflatex", "-interaction=nonstopmode", "main.tex"]):
        subprocess.run(cmd, cwd=d)


def reproduce(a):
    TASKS["train"](a)
    TASKS["select"]([])
    TASKS["assets"]([])


def smoke(a):
    env = {**os.environ, "VCK_SMOKE": "1"}
    for args in (["02_preprocess.py"], ["03_score_concepts.py"], ["04_fit_fuzzifiers.py"], ["05_train_fdt.py"],
                 ["06_train_baselines.py"], ["08_dev_selection.py"], ["09_final_eval.py", "--force", "smoke"],
                 ["10_leakage_audit.py"], ["11_alignment.py"], ["12_make_paper_assets.py"]):
        sh(S(args[0]), *args[1:], env=env)
    print("smoke run complete: see smoke/results, smoke/figures, smoke/paper/tables")


def pack_colab(_):
    """Zip what the GPU notebook needs. Test/expert LABELS are deliberately excluded."""
    import zipfile
    out = ROOT / "colab_bundle.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for sub in ("src", "scripts", "configs"):
            for p in (ROOT / sub).rglob("*"):
                if p.is_file() and "__pycache__" not in p.parts:
                    z.write(p, p.relative_to(ROOT))
        for name in ("requirements.txt", "run.py"):
            z.write(ROOT / name, name)
        proc = ROOT / "data" / "processed"
        for p in proc.glob("*.parquet"):
            if p.name in ("test_labels.parquet", "expert_labels.parquet"):
                continue
            if p.name.endswith(("_docs.parquet", "_labels.parquet", "_sentences.parquet")):
                z.write(p, p.relative_to(ROOT))
        pairs = ROOT / "features"
        for p in pairs.rglob("*.parquet"):
            if not any(part.startswith("inlegalbert") for part in p.parts):   # B9 and P9 outputs stay home
                z.write(p, p.relative_to(ROOT))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB) - upload it to Google Drive/MyDrive/vck/")


TASKS.update({"paper": paper, "reproduce": reproduce, "smoke": smoke, "pack-colab": pack_colab})

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in TASKS:
        print(__doc__)
        sys.exit(1)
    TASKS[sys.argv[1]](sys.argv[2:])
