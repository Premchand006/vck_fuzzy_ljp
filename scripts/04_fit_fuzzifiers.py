"""M5 fuzzifiers (all methods x T on train) + concept-validity sanity checks (spec §12.6, train/dev only)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import pointbiserialr  # noqa: E402

from src.concepts.inventory import load_concepts  # noqa: E402
from src.data.labels import get_labels  # noqa: E402
from src.fuzzy.fuzzifier import StrongTriangularFuzzifier  # noqa: E402
from src.pipeline import concept_data  # noqa: E402
from src.utils.io import cfg, path, save_json, save_results  # noqa: E402


def main():
    c = cfg()
    concepts = load_concepts()
    names = [k.id for k in concepts]
    ids, Z = concept_data("train")
    y = get_labels("train", ids)
    merges = []
    for method in ["quantile", "fcm", "gmm", "kmeans"]:
        for T in [2, 3, 5]:
            f = StrongTriangularFuzzifier(method, T, c["fuzzy"]["delta"], c["seed"], c["fuzzy"]["fcm_m"]).fit(Z, names)
            path("models", f"fuzzifier_{method}_T{T}.json").write_text(f.to_json())
            merges += [{"method": method, "T": T, **m} for m in f.merge_log_]
    save_results(pd.DataFrame(merges or [{"method": "none"}]), "fuzzifier_merges")

    # ---- §12.6 sanity checks ---------------------------------------------------------------
    rows = []
    for k, cpt in enumerate(concepts):
        r, p = pointbiserialr(y, Z[:, k]) if Z[:, k].std() > 0 else (np.nan, np.nan)
        rows.append({"concept": cpt.id, "name": cpt.name, "group": cpt.group, "mean": Z[:, k].mean(),
                     "std": Z[:, k].std(), "dead": bool(Z[:, k].std() < 0.02),
                     "pointbiserial_r": r, "pointbiserial_p": p,
                     "frac_above_0.7": float((Z[:, k] > 0.7).mean())})
    diag = pd.DataFrame(rows)
    save_results(diag, "concept_diagnostics")
    active = [k for k in range(len(names)) if not diag["dead"].iloc[k]]
    save_json({"active": active, "names": [names[k] for k in active],
               "dropped_dead": [names[k] for k in range(len(names)) if k not in active]},
              path("models", "active_concepts.json"))
    corr = pd.DataFrame(np.corrcoef(Z.T), index=names, columns=names)
    corr.reset_index().rename(columns={"index": "concept"}).pipe(save_results, "concept_corr")
    flags = [{"a": names[i], "b": names[j], "rho": corr.iloc[i, j]}
             for i in range(len(names)) for j in range(i + 1, len(names)) if abs(corr.iloc[i, j]) > 0.8]
    save_results(pd.DataFrame(flags or [{"a": "none", "b": "none", "rho": np.nan}]), "concept_corr_flags")
    subj = [names.index(x) for x in ("C03", "C04", "C05", "C06") if x in names]
    excl = float(((Z[:, subj] > 0.7).sum(1) > 1).mean()) if subj else np.nan
    save_results(pd.DataFrame([{"split": "train", "frac_multi_subject": excl,
                                "n_dead": int(diag["dead"].sum())}]), "concept_exclusivity")
    print(diag[["concept", "mean", "std", "pointbiserial_r", "dead"]].to_string(index=False))
    print("subject-matter multi-assignment fraction:", round(excl, 3))


if __name__ == "__main__":
    main()
