# vck-fuzzy-ljp

**Knowing When Not to Predict: a fuzzy concept-bottleneck decision tree with membership-based abstention for Indian Supreme Court judgment prediction.**

This repository implements the blueprint in `../Project/project.md` (v1.0, 20 Nov 2026), with refinements R1 (typed abstention) and R2 (concept-group leakage audit) approved.

> **New here? Read [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md).** It is the step-by-step list of what *you* have to do, in order, with commands.

## Integrity rules (non-negotiable)

1. **Every number in the paper comes from `results/*.csv`.** Only `scripts/12_make_paper_assets.py` turns those CSVs into `paper/tables/*.tex` and `paper/numbers.tex`.
2. **Test labels are locked.** `src/data/labels.py` refuses to return test/expert labels unless scripts 09–13 unlock them. `tests/test_no_test_leak.py` enforces this statically.
3. **The test set is evaluated once.** Script 09 checks three things before it runs: the preregistration says `STATUS: COMMITTED`, the concepts are frozen (SHA), and the configs match `docs/frozen_config.json`. It then writes a lock file, and any rerun needs a logged reason.
4. **Post-hoc is labelled.** Analyses after the test run (`scripts/13_posthoc.py`) follow a plan committed in `docs/decisions.md` before they run, write only `results/posthoc_*.csv`, and are captioned *Post-hoc* in the paper.
5. **No synthetic data.** The old project's synthetic data is not in this repository (`archive/legacy_synthetic/README.md`).

## Pipeline

```
01 download ─► 02 preprocess ─► 03 concept scoring (encoder + NLI) ─► 04 fuzzifiers + concept diagnostics
                                                                     ─► 05 FDT dev grid + pruning
                                                                     ─► 06 baselines B0–B8, B10 (+ E2 matched models)
                                       07 InLegalBERT (GPU / Colab) ─┘
08 dev selection: R1 abstention (a,b,λ), ablation models, 5×2cv, FREEZE
   ─► [commit docs/preregistration.md] ─► 09 FINAL TEST RUN (once) ─► 10 leakage audit ─► 11 alignment
   ─► 12 tables / figures / numbers.tex / examples ─► paper/main.tex
   ─► 13 POST-HOC analyses P1–P9 (plan committed in docs/decisions.md before running) ─► 12 again
```

| Task | Command | Where it runs | Rough time |
|---|---|---|---|
| Environment check | `python run.py env` | PC | seconds |
| Unit tests | `python run.py test` | PC | about 10 s |
| Data | `python run.py data` | PC | about 5–15 min |
| Concept-scoring pilot (300 train docs) | `python run.py pilot` | PC (CPU) | about 15–30 min (estimate) |
| Concept scoring, all splits | `python run.py features` | PC (CPU, resumable), or Colab | **hours on CPU** (benchmarked by the pilot) |
| Freeze concepts | `python run.py freeze-concepts` | PC | seconds |
| Fuzzifiers, FDT, baselines | `python run.py train` | PC | about 10–40 min (TF-IDF is the slow part) |
| InLegalBERT × 3 seeds | `notebooks/colab_gpu_stages.ipynb` | Colab T4 | about 2–3 h |
| Dev selection + freeze | `python run.py select --cv` | PC | minutes |
| Final test run, leakage, alignment | `python run.py eval` | PC | minutes |
| Paper assets | `python run.py assets` | PC | about 1 min |
| Post-hoc analyses (P1–P9) + assets | `python run.py posthoc` | PC | about 5–10 min |
| Smoke test (200/100/100 docs) | `python run.py smoke` | PC | about 15–30 min |

Python: `.venv` (Python 3.10). Activate it with `.venv\Scripts\activate`, or call `.venv\Scripts\python.exe run.py <task>`.

## Layout

```
configs/     base.yaml, concepts.yaml (frozen), fdt_grid.yaml, baselines.yaml, inlegalbert.yaml
src/         data/ concepts/ fuzzy/ abstain/ baselines/ eval/ reporting/ utils/ pipeline.py
scripts/     01–13 (one stage each; 09 is the only test evaluation; 10–13 read test labels for audits/reporting)
tests/       fuzzifier, FDT (Prop. 1, crisp limit, synthetic rule, pruning), selective (Prop. 2, oracle),
             no-test-leak, concepts schema, synthetic end-to-end
notebooks/   colab_gpu_stages.ipynb (InLegalBERT, optional GPU concept scoring, optional Tier-2 LLM)
docs/        USER_GUIDE.md, preregistration.md, decisions.md, concept_changelog.md, concepts.sha256
paper/       main.tex (IEEEtran, FUZZ-IEEE), refs.bib, tables/ (generated), numbers.tex (generated)
results/     every CSV (with provenance columns: git_commit, config_hash, concepts_sha, data_revision, timestamp)
figures/     F2–F7 (PDF + PNG)
data/ features/ models/   git-ignored artefacts
```

## Mapping to the blueprint

| Blueprint | Code |
|---|---|
| §6.2 concept scoring | `src/concepts/score_tier1.py` |
| §6.3 strong triangular partitions (quantile / FCM-FPC / GMM / k-means++) | `src/fuzzy/fuzzifier.py` |
| §6.4–6.5 multiway FDT, Prop. 1, weakest-link pruning, rules | `src/fuzzy/fdt.py` |
| §6.6 S_marg, R1 (κ, ν, S_typed, abstention types) | `src/abstain/scores.py` |
| §6.7 AURC, E-AURC, acc@coverage, ECE | `src/abstain/selective.py` |
| §6.8 leakage audit | `scripts/10_leakage_audit.py`, `src/eval/leakage.py` |
| §6.9 alignment | `scripts/11_alignment.py`, `src/eval/alignment.py` |
| §10 baselines B0–B10 | `src/baselines/*`, `scripts/06_*.py`, `scripts/07_*.py` |
| §11 ablations A1–A12, sensitivity | `scripts/08_dev_selection.py` (fit), `scripts/09_final_eval.py` (test) |
| §12.5 McNemar, bootstrap, Holm, 5×2cv | `src/eval/stats.py` |
| §13 tables T1–T9, figures F2–F7 | `src/reporting/make_tables.py`, `make_figures.py`, `examples.py` |

Departures from the blueprint and resolved uncertainties are listed in [`docs/decisions.md`](docs/decisions.md).
