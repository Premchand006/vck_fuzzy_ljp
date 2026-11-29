# Decisions log

Every design decision that departs from, or resolves an open point in, `project.md` (the blueprint) is
recorded here. Lines prefixed `[auto, <script>]` are appended by scripts.

## Author decisions (20 Nov 2026)

- **R1 (typed abstention): APPROVED.**
- **R2 (concept-group leakage audit): APPROVED.**
- **Target venue: FUZZ-IEEE 2027** (deadline reported as 15 Jan 2027; reconfirm on the official site). The paper uses the IEEEtran conference format: 6 pages plus references.
- **Compute: hybrid.** The local machine has no CUDA GPU (Intel Arc iGPU, 31 GB RAM, 22 threads), so:
  - Concept scoring (Tier 1) runs locally on CPU, with resumable checkpoints.
  - InLegalBERT (B9) and the optional Tier-2 LLM run on a Colab GPU via `notebooks/colab_gpu_stages.ipynb`.
- **Project folder:** `d:\Research\VCK_Legal\vck-fuzzy-ljp` (separate from the old MATLAB project).

## Resolved uncertainties (§19.3)

| ID | Resolution |
|---|---|
| U1 | The IL-TUR repo has plain parquet files under `cjpe/` (`single_train`, `single_dev`, `test`, `expert`, `multi_*`). Route B (parquet download, no loading script) is used, so the `datasets<4` pin is not needed for loading. |
| U7 | `fuzzytree` imports `sklearn.utils.validation.validate_data`, so it needs **scikit-learn ≥ 1.6**. The pin moved from 1.5.x to 1.6.1. |
| U5 | CLMN (arXiv 2510.10063 v2, 30 Mar 2026; arXiv only) was read on 20 Nov 2026. Findings: one dataset family (aug-CEBaB-yelp, restaurant reviews) and **no legal data**; continuous concept embeddings **concatenated with the text features** (Eq. 10), so the bottleneck is incomplete; the fuzzy part is a differentiable min/max rule layer used for **explanation only** (final predictions come from the direct head); **no decision trees, no linguistic terms, no abstention**. The novelty wording in §2.3 stands unchanged. |
| **CRITICAL** | **IL-TUR `single_dev` contains the entire test set.** The split audit found dev ∩ test = 1,517 ids and 1,517 identical texts, and 2,511 = 994 + 1,517. Selecting on it would have meant tuning on test. `scripts/02_preprocess.py` therefore removes every dev document whose id or text is in test/expert, which leaves the original ILDC dev set (expected 994; see `results/split_audit.csv`). **Report this in the paper (Data section).** |
| **ILDC text artefacts** | In the corpus text, the first three characters of lowercase "co?" tokens were replaced by "company" (companyrt = court, companytention = contention; about 443k occurrences in train), and "no?" tokens by "number" (numberice = notice, numbermal = normal, "numberreason" = "no reason"). Standalone "not"/"now" also became "number"; for example "does number sit" occurs about 121k times after an auxiliary verb. Capitalised forms are intact. Negation matters for NLI, so `src/data/preprocess.py::fix_ildc_artifacts` reverses them deterministically and without labels. The replacement is the candidate most frequent among *uncorrupted* train tokens (≥ 3 occurrences); failing that, a unique match in the BERT word list; "AUX number" → "AUX not". Otherwise the token is left unchanged. On 300 train documents this restored about 92% of the "co" and about 98% of the "number" corruptions, and every spot-checked case was correct. Per-split counts are in `results/ildc_artifact_fixes.csv`. The same cleaned text feeds **every** model (TF-IDF, keywords, concepts, InLegalBERT). Expert rationale sentences are already clean. **Report this in the paper.** |
| U2 | HF `single_dev` has **2,511** documents (download of 20 Nov 2026); after removing the test documents, **994** remain (see the CRITICAL row). Train has 5,082, test 1,517, expert 56. Labels are int 0/1. Train class balance: 1,935 accepted / 3,147 rejected (38.1% accepted). |
| U3 | Every split has `expert_1..expert_5` columns, all `None` except in `expert`. An expert cell is a dict `{'label': 0/1, 'rank1': [sentences], …, 'rank5': [...]}`, where `label` is that expert's own outcome call. Alignment uses only the `rank*` keys; expert sentences are re-split with the ≥ 4-token rule, which gives a median of 81 per document. |
| U4 | Resolved by `results/split_audit.csv` (see the run log). 5 train documents overlapping held-out splits or duplicated were dropped. |

## Implementation deviations from the blueprint

- **Python 3.10** instead of 3.11: it is the only working interpreter on the machine. No code depends on 3.11.
- **Sentence splitting** uses `spacy.blank("en")` + `sentencizer` (rule-based, which is what the blueprint actually asks for) instead of loading `en_core_web_sm`. Legal abbreviations are protected by masking their periods before splitting.
- **§7.7 check 4 ("training accuracy monotone in depth") is relaxed.** For a fuzzy weighted-vote tree it is not a theorem. What *is* guaranteed is that the fuzzy misclassification cost R(T) is non-increasing, and the test asserts that. Crisp accuracy is only required to stay within 1 point. On the synthetic AND task, accuracy goes 87.2% → 87.0% from depth 3 to 4, while R(T) stays at 0.1751.
- **Position audit in one pass.** Retrieval for the full, first-half and second-half variants is computed together, and NLI runs once on the union of selected pairs. Per-pair scores are stored (`features/pairs/`), so the A8 aggregator and A12 retrieval depth (m ≤ m_max) need no rescoring.
- **Dead concepts** (std < 0.02 on train) are dropped automatically by `scripts/04` (`models/active_concepts.json`) and reported.
- **The "best" FDT** is the dev-best grid config, followed by the dev-best subtree on its weakest-link pruning path (§6.4).
- **Test-label lock.** `src/data/labels.py` refuses to return test/expert labels unless `enable_test_access()` was called, and only scripts 09–12 call it (static test `tests/test_no_test_leak.py`).

- **U6 resolved:** `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` has id2label {0: entailment, 1: neutral, 2: contradiction}. The scorer reads the indices from the config and aborts if a known entailment pair scores a ≤ 0.
- **CPU throughput (measured 20 Nov 2026 on the plumbing fixture):** NLI fp32 ≈ 65 pairs/s on 16 threads, and end to end ≈ 19.5 docs/min at 160 pairs/doc. Real ILDC documents yield up to about 240 pairs/doc (the full, first and second retrieval sets overlap less), so the full run is estimated at **about 10–12 h on CPU**. The Day-3 pilot gives the real figure. Alternative: the Colab switch in the notebook.
- **int8 dynamic quantization of the NLI model was tested and REJECTED:** it is only 1.35× faster, and its scores correlate at r = 0.09 with fp32 (mean |Δa| = 0.14), which would corrupt the concept scores.
- **Abstention typing:** "conflict" additionally requires κ > 0. If 75% or more of dev cases fire only one class, κ₀.₇₅ = 0, and the plain blueprint rule (κ ≥ κ₀.₇₅) would label every abstained case "conflict".
- **Plumbing test:** scripts 02→12 were run end to end on a throwaway fake-text fixture in the session scratchpad (never in this repo). It exposed and fixed: a provenance print path, the κ₀.₇₅ = 0 typing bug, figure layout (F2 colour-by-term, F5, F7), and the preregistration guard, which a substring match had let through (it now needs a standalone `STATUS: COMMITTED` line).

## Decisions of 24 Nov 2026 (after the train/dev diagnostics, before any test run)

- **Concepts frozen as v0 (no edits).** Author spot-check (`results/concept_spotcheck.csv`, 200 rows) gives an overall precision of 126/200 = 63%. Strong (>= 0.8): C03-C07, C11, C13. Weak (<= 0.3): C02, C08, C09, C14, C15, C16. The criterion: a sentence counts only if it states the concept about *this* case, by the actor the concept names (cited precedents and lower-court findings = 0). The weak concepts also carry no outcome signal on train (|r_pb| < 0.05), so rewriting them was judged not worth a full rescore. The FDT reached about 0.63 dev accuracy (> 0.58 risk-#2 bar). SHA in `docs/concepts.sha256` (47c5c190...). **Report the spot-check precision and the weak concepts as a limitation.**
- **C13 ("court finds error below") carries almost all of the signal** (r_pb = 0.365; all others |r| < 0.09; a 3-leaf FDT on C13 reaches dev macro-F1 0.613). It is close to the verdict itself, so the R2 leakage audit and the paper must discuss it explicitly.
- **Class weighting added (departure from the blueprint).** Train is 38.1% accepted, but dev and test are 50/50, and every unweighted model under-predicted "accepted" (dev recall 0.37-0.46). `configs/base.yaml -> class_weight: balanced` now applies inverse train-class-frequency weights w_c = n / (2 n_c), from TRAIN labels only, to every trained model: the FDT (root membership = class weight, so all counts, CFs and pruning costs are weighted; this also covers B8, the ablations and the leakage-audit FDTs), B3-B6 and E2 (`class_weight='balanced'`), B7 fuzzytree (`sample_weight`), B10 ANFIS (weighted BCE), B1 (`class_weight`), B2 (`sample_weight` through `CalibratedClassifierCV`, so the sigmoid calibration does not restore the train prior), the lexicon leakage probe, and B9 InLegalBERT (weighted cross-entropy). No dev or test label is used to set the weights. Test: `tests/test_class_weight.py`.
  - Unweighted dev results before the change (run of 24 Nov 2026, not kept as CSV), for the record: FDT (19 leaves) macro-F1 0.616 / acc 0.63; B3 0.614/0.632; B4 CART 0.626/0.638; B5 RF 0.614/0.636; B6 HGB 0.611/0.634; B7 fuzzytree 0.620/0.636; B10 ANFIS 0.610/0.627; B8 keyword-FDT 0.542/0.560; B1 TF-IDF+LR 0.632/0.654; B2 TF-IDF+SVM 0.606/0.634.

## Run log (appended by scripts)

- [auto, 05_train_fdt] Dev-selected FDT: D=3, n_min=10, beta=0.85, leaves after dev pruning=19, dev macro-F1=0.6159

- [auto, 05_train_fdt] Dev-selected FDT: D=2, n_min=10, beta=0.85, leaves after dev pruning=7, dev macro-F1=0.6438

## Test-run record and post-test audit (28 Nov 2026)

**Actual timeline (from file mtimes and `results/logs/`; reported as-is in the paper):**
- 12:13 InLegalBERT outputs copied to `features/inlegalbert/`; 12:15 script 08 run (dev only).
- 12:22:16 `docs/preregistration.md` set to `STATUS: COMMITTED`. **It was not git-committed before the
  test run**, and its date/author fields were left blank. Its hypothesis/analysis content is unchanged
  from git commit 656ec3c/9e447e5 (only the STATUS line differs), so the *plan* predates the test run,
  but the commit that would prove the status change does not exist. The paper says so.
- 12:22:22 first test run (09, 10, 11); 12:42 script 12 (assets).
- 12:48:53 script 08 re-run (dev only) because the InLegalBERT files had not been found by the first
  run; `models/fdt_main.pkl` unchanged (hash checked by 09). 12:49:19 test rerun with
  `--force` (logged in `results/logs/test_reruns.log`); 10 and 11 re-run.
- **Bug found by the audit:** script 12 had not been re-run after the rerun, so every table, figure,
  `numbers.tex` and `results/hypotheses.csv` came from the first run (no InLegalBERT, H5 missing from the
  Holm family). Script 12 was re-run on 28 Nov; Holm is now over all 8 rows as registered. No model,
  prediction or test metric changed.
- **Bug found by the audit:** `.gitignore` entry `data/` also ignored `src/data/` (label lock,
  preprocessing incl. the ILDC artefact fix, loaders). Anchored to `/data/` (and `/features/`,
  `/models/`, `/smoke/`); `src/data/` is now committed.

**Audit findings that change the paper's framing (all from already-computed test results):**
- The dev-selected FDT uses 2 concepts (C13, C04); the rule base is essentially a threshold on C13.
- R1: dev selected (a, b) = (0, 0), so S_typed is identical to S_marg and H3's difference is 0 by
  construction (a null result, reported as such). Contribution C2 is reworded accordingly.
- H7/H7b: the union of the five experts' rank1-5 sentences has more sentences than the document for
  most documents, so random sentences hit 98% of the time; the pre-registered H7 test cannot discriminate.
- InLegalBERT: best epoch = last epoch for 2 of 3 seeds (under-trained); it predicts "accepted" for 29%
  of a 50/50 test set.
- Ablation rows (A1-A12, sensitivity) were fitted from the dev-best grid configuration *without* the
  dev-selected weakest-link pruning (9 leaves vs 7), so "one factor changed" holds relative to the
  unpruned tree. Disclosed in the T5 caption.

**Post-hoc analysis plan — written and committed BEFORE running `scripts/13_posthoc.py`.**
Every result is labelled *post-hoc* in the paper and is never used to change the main model.
- P1 near-duplicates: TF-IDF (fit on train text only, label-free) cosine >= 0.9 between a dev/test
  document and any train document; report the fraction with the same label, and every model's test
  accuracy / macro-F1 on the de-duplicated test set with exact McNemar vs the FDT.
- P2 concept dominance: class-weighted LogReg on each single concept, on G1 only, G2 only, all but C13
  (train-fit, test-scored); agreement of the FDT with a dev-thresholded C13 rule.
- P3 fuzzy vs crisp: paired bootstrap (B = 10,000, seed 2026) of the test AURC and accuracy difference
  between A5 (crisp) and the matching fuzzy model (A1_quantile, same unpruned base); same for A6 (winner).
- P4 strictly matched H1: H1's statistic restricted to the budgets where the FDT actually has L leaves.
- P5 stability: repeated stratified 5-fold CV (2 repeats) on train U dev, and Dietterich's 5x2cv t-test,
  FDT vs CART / LogReg / RF (the 5x2cv listed in the README was never run).
- P6 alignment redesign (exploratory): expert-salient set = sentences marked by >= 3 of 5 experts
  (consensus) and, separately, rank1 sentences of any expert; FDT vs random (1000 draws) vs last-k.
- P7 permutation null: FDT refit on 20 label permutations of train.
- P8 InLegalBERT diagnostics: best epoch per seed, predicted-accepted rate, mean confidence, ECE.
- P9 (added 28 Nov 2026, before any retrained model exists): InLegalBERT retrained with 6 epochs instead of 3
  (`scripts/07_train_inlegalbert.py --epochs 6 --tag inlegalbert_e6`, Colab), best epoch still chosen on dev,
  same seeds and median-dev seed rule. Outputs go to `features/inlegalbert_e6/`; the registered B9 files are never
  touched. Reported per seed and for the median-dev seed: test accuracy, macro-F1, ECE, predicted-accepted rate,
  exact McNemar and paired-bootstrap accuracy difference vs the FDT, on the full and the de-duplicated test set.
  It is a post-hoc robustness check of H5, not a replacement for it.
- Found during the audit: the notebook's "copy back" instruction contained a Windows path whose `\v` and `\f`
  had become control characters, which is the likely cause of the misplaced InLegalBERT files that forced the
  logged test rerun. Fixed.
- P9 run preparation (28 Nov 2026, before the retrain):
  - Training now has optional epoch-level checkpointing (`--ckpt-dir`, on Drive). Resume is engineering only:
    on the PC, an uninterrupted run and one killed after epoch 1 and resumed gave bit-identical weights,
    scheduler step and predictions (tiny BERT, CPU).
  - The retrain has its own notebook, `notebooks/colab_p9_inlegalbert_e6.ipynb`.
  - Script 13 refuses a partial P9 set: all three seeds, 6 epochs each, and the dev and test files.
  - The test-access log entry at 22:08:54 is a P9 dry run. It used *copies of the registered 3-epoch B9 files*
    to check the analysis code path. Its output was printed, not saved, and the copies were deleted. It
    reproduced the registered B9 numbers (seed 42: test acc 0.686, predicted-accepted rate 0.287), so no new
    information was produced.
- P9 outcome (29 Nov 2026; Colab run with no resumes, analysed by `python run.py posthoc`):
  - All three seeds peaked before the cap (best epochs 5, 4, 4 for seeds 13, 42, 2026), so the 6-epoch budget is
    not binding.
  - Median-dev seed 2026: test accuracy 69.3% vs the FDT's 63.3%. Δacc +5.9 points [+2.8, +9.1] on the full
    test set and +5.8 [+2.5, +9.1] de-duplicated; McNemar p = 0.0003. Across seeds, Δ ranges from +5.9 to +7.4.
    H5's conclusion (InLegalBERT > FDT) holds and the gap is slightly larger than in the registered run (+5.2).
  - The lean toward "rejected" persists. Predicted-accepted rate on test is 35–41%, against a true rate of 50%.
    It is also present on dev (33–38%), so it is a property of the model, not of the test set. ECE is 0.23–0.26.
  - Re-running P1–P8 in the same run reproduced every value exactly; only provenance columns changed.
