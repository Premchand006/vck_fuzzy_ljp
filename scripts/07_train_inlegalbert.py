"""B9 InLegalBERT, 3 seeds (GPU strongly recommended: run via notebooks/colab_gpu_stages.ipynb).

  python scripts/07_train_inlegalbert.py                 # seeds from configs/inlegalbert.yaml
  python scripts/07_train_inlegalbert.py --seeds 13 --no-mc
  python scripts/07_train_inlegalbert.py --epochs 6 --tag inlegalbert_e6   # POST-HOC, separate outputs
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.baselines.inlegalbert import train_seed  # noqa: E402
from src.utils.io import is_smoke, load_yaml  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--no-mc", action="store_true", help="skip MC-dropout (cut-list item 3)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None, help="POST-HOC: override the registered epoch count")
    ap.add_argument("--tag", default="inlegalbert", help="POST-HOC: output folder name (default = registered B9)")
    ap.add_argument("--ckpt-dir", default=None,
                    help="epoch-level checkpoint folder (e.g. on Drive); a run resumes from it. {seed} is filled in")
    a = ap.parse_args()
    seeds = a.seeds or load_yaml("inlegalbert.yaml")["seeds"]
    limit = a.limit or (64 if is_smoke() else None)
    import torch
    if not torch.cuda.is_available():
        print("WARNING: no CUDA GPU - InLegalBERT on CPU takes many hours per seed. Use the Colab notebook.")
    for s in seeds:
        ck = a.ckpt_dir.format(seed=s) if a.ckpt_dir else None
        print(train_seed(s, mc_dropout=not a.no_mc, limit=limit, epochs=a.epochs, tag=a.tag, ckpt_dir=ck))
