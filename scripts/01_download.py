"""M1: download IL-TUR CJPE parquet files (Route B) into data/raw/.

Prerequisite (once): accept the dataset conditions at
https://huggingface.co/datasets/Exploration-Lab/IL-TUR while logged in, and `hf auth login`
(or `huggingface-cli login`) on this machine.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.load_iltur import download  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--multi", action="store_true", help="also download multi_train (optional ablation)")
    a = ap.parse_args()
    try:
        info = download(a.multi)
    except Exception as e:  # noqa: BLE001
        if "gated" in str(e).lower() or "403" in str(e) or "restricted" in str(e).lower():
            sys.exit("ACCESS DENIED: open https://huggingface.co/datasets/Exploration-Lab/IL-TUR, log in and "
                     "click 'Agree and access repository', then re-run.\n" + str(e)[:300])
        raise
    print("dataset revision:", info["revision"])
