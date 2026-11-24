"""Every table (paper/tables/*.tex), figure (figures/*.pdf), the hypothesis table with Holm
correction (results/hypotheses.csv), paper/numbers.tex macros and E7 examples - from results/ only."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.labels import enable_test_access  # noqa: E402
from src.reporting.make_figures import all_figures  # noqa: E402
from src.reporting.make_tables import all_tables  # noqa: E402

if __name__ == "__main__":
    enable_test_access("scripts/12_make_paper_assets.py")   # examples show gold labels from results/
    all_tables()
    all_figures()
    try:
        from src.reporting.examples import build
        build()
    except Exception as e:  # noqa: BLE001
        print("[examples] skipped:", type(e).__name__, e)
