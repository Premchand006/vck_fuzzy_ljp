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

## Run log (appended by scripts)
