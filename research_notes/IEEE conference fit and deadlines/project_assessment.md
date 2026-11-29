# Project assessment: is vck-fuzzy-ljp ready for an IEEE conference, and which tier?

Assessed on 2026-11-29. The assessment is read-only: no project file was changed. Project evidence is cited by file path (relative to `d:\Research\VCK_Legal\vck-fuzzy-ljp\`). External evidence is cited by URL.

## What exactly does the project do?

### Takeaway
The project is a carefully audited and pre-registered study on the public ILDC_single benchmark (Indian Supreme Court, binary accepted/rejected). It is not a new SOTA model. A frozen retrieve-then-NLI stack scores 16 author-defined concepts, a multiway fuzzy decision tree (FDT) over linguistic terms of those scores makes the prediction, and the rule firing strengths drive abstention. The final model has 7 rules over 2 concepts, with 63.3% test accuracy against 68.6% for InLegalBERT.

### Cited Findings (project evidence)
- **Task and framing.** Binary outcome "categorisation" (not forecasting) on IL-TUR CJPE splits. Training uses `single_train`, all selection uses the de-contaminated `single_dev`, the official test split is evaluated once, and a 56-document expert subset is used for alignment. — `paper/main.tex` (Problem and Data); `docs/preregistration.md` §1
- **Split sizes after cleaning.** Train 5,077, dev 994, test 1,517, expert 56. Train is 38.1% accepted; dev and test are 50/50. — `paper/numbers.tex` (`\NTrain` … `\NExpert`); `docs/decisions.md` (U2)
- **Method.**
  - Retrieval: top-5 sentences per concept by sentence-encoder cosine.
  - Concept score: DeBERTa-v3 NLI, entailment minus contradiction.
  - Fuzzification: strong triangular (Ruspini) partitions at train quantiles.
  - Tree: multiway FDT with fuzzy Gini splits, class-balanced root membership and weakest-link pruning.
  - Proposition 1: partition of unity.
  - Proposition 2: margin, max-membership and entropy are equivalent in the binary case.
  - Typed abstention score: S_typed = margin·(1−κ)^a·ν^b.

  — `paper/main.tex` (Method); `configs/concepts.yaml`; `docs/decisions.md` (U6)
- **Baselines.** Majority; TF-IDF+LogReg and TF-IDF+LinearSVM; on the same concepts, sparse LogReg, CART, RF, HistGradBoost, soft fuzzytree and ANFIS; a keyword FDT (input design of Mukhopadhyay et al. 2025); InLegalBERT fine-tuned on the last 512 tokens (3 seeds). All are class-weighted and tuned on dev. — `paper/main.tex` (Experimental Setup); `paper/tables/T2_main.tex`
- **Main test results (accuracy / macro-F1).**

  | Model | Acc | Macro-F1 |
  |---|---|---|
  | FDT | 63.3 | 63.0 |
  | TF-IDF+LR | 64.4 | 63.4 |
  | TF-IDF+SVM | 64.9 | 64.7 |
  | CART | 63.6 | 62.6 |
  | RF | 63.7 | 62.9 |
  | Keyword-FDT | 58.7 | 57.9 |
  | InLegalBERT | 68.6 (68.1±0.5 over seeds) | 67.1 |

  No concept model differs from the FDT under McNemar. — `paper/numbers.tex`; `results/main_results.csv`; `paper/tables/T2_main.tex`
- **Interpretability.** 7 rules, mean length 1.86, depth 2, 2 concepts (C13 "court finds error below" and C04). — `paper/numbers.tex` (`\FDTrules`, `\FDTconcepts`); `docs/decisions.md` (audit of 28 Nov)
- **Selective prediction.**
  - AURC: FDT 0.283; sparse LR 0.287; HistGB 0.283; InLegalBERT 0.201.
  - ECE: FDT 0.029 vs InLegalBERT 0.214.
  - Acc@80% coverage: FDT 66.2 vs InLegalBERT 72.2.

  Dev selected (a,b) = (0,0), so typed abstention reduces to the margin and H3 is null by construction. — `results/selective.csv`; `paper/numbers.tex`
- **Post-hoc result in fuzziness's favour.** The crisp ablation leaves accuracy unchanged (Δ −0.1 [−1.3, +1.1]) but worsens AURC by +0.047 [+0.029, +0.065]. The crisp tree has only 9 distinct confidence values, against 1,515 for the fuzzy tree. — `paper/numbers.tex` (`\DAurcCrisp*`, `\NDistinct*`)
- **Concept dominance (post-hoc).**
  - LR on C13 alone: 63.3%.
  - All other 15 concepts: 53.8%.
  - G1 (case-profile) only: 53.6%.
  - The FDT agrees with a single C13 threshold on 94.5% of cases.
  - First-half text: 53.7%; second half: 64.5%.

  — `paper/numbers.tex`; `paper/tables/T6_leakage.tex`
- **Data findings.**
  - The IL-TUR `single_dev` split contains all 1,517 test documents.
  - Systematic "co?"→"company" and "no?"→"number" substitutions corrupt negation ("does number sit" about 121k times).
  - 40 test and 27 dev near-duplicates of training documents (97.5% and 100% same label). TF-IDF-LR is 97.5% accurate on those 40, and on the de-duplicated test set it ties the FDT (63.5 vs 63.5).

  — `docs/decisions.md` (CRITICAL row, "ILDC text artefacts"); `paper/numbers.tex` (`\NDup*`, `\AccOnDups*`)
- **P9 robustness check (6-epoch InLegalBERT, post-hoc).** The median seed reaches 69.3% accuracy, Δ vs FDT +5.9 [+2.8, +9.1] (de-duplicated +5.8). It still predicts "accepted" for only 35–41% of cases. The macros exist in `numbers.tex`, but the paper text has not been updated yet. — `docs/decisions.md` (P9 outcome); memory note `audit-2026-11-28.md`
- **History.** Six commits from 20–29 Nov 2026: pipeline, concept freeze, test run, post-hoc P1–P8, then P9. — `git log`

### Inferences
- The defensible paper is an "audited negative and diagnostic study plus a fuzzy method", which is how the draft is now framed. It is not a "new method that wins" paper. The abstract says "We do not claim state-of-the-art accuracy."
- The FDT is effectively a one-concept threshold rule. That supports the diagnostic story, but it weakens any claim that the fuzzy tree learns rich interpretable legal rules.

### Gaps
- I did not compile the LaTeX (no local TeX). The page count is estimated below, not measured.

## Novelty relative to existing literature

### Takeaway
The individual ingredients are well known: fuzzy decision trees, concept bottlenecks, selective prediction and ILDC. The combination (a complete concept bottleneck feeding a linguistic FDT with membership-based abstention on Indian LJP) appears new, and so do the data-integrity findings. For a fuzzy-systems venue, novelty is moderate. For an NLP venue it is low on the method and moderate to high on the audit.

### Cited Findings
- **ILDC/CJPE.** ILDC (about 35k SC judgments; ILDC_single 5,082 docs, ILDC_multi 32,305, expert 56) is the standard Indian LJP benchmark. The best ILDC model reached 78% accuracy, against 94% for human experts. — [IL-TUR, arXiv 2407.05399](https://arxiv.org/html/2407.05399v2); [ILDC abstract, arXiv 2105.13562](https://arxiv.org/abs/2105.13562)
- **IL-TUR CJPE baselines.** These train on ILDC_multi. Hierarchical InLegalBERT+BiLSTM reaches 81.31% macro-F1 (LegalBERT 78.21, BERT 71.14). Hierarchical models beat last-512-token models. GPT-3.5/4 in few-shot settings fall below SOTA (the IL-TUR leaderboard baseline lists GPT-4 zero-shot at 68.29 mF1). — [IL-TUR](https://arxiv.org/html/2407.05399v2); [IL-TUR leaderboard baseline.csv](https://huggingface.co/spaces/Exploration-Lab/IL-TUR-Leaderboard/blob/43e9429f1a1c60e62a55bed292b13584a7b87300/submissions/baseline/baseline.csv)
- **Published ILDC_single scores.**

  | Model | Acc | Macro-F1 |
  |---|---|---|
  | XLNet+BiGRU (best) | 76.32 | 76.55 |
  | RoBERTa+BiGRU | 72.95 | — |
  | BERT+BiGRU | 63.89 | — |
  | HAN | 55.44 | — |
  | Doc2vec+BiGRU+att | 59.23 | — |

  These come from an aggregator page that reproduces the ILDC paper's results (dated May 2021). I could not read the original PDF table to confirm which training split each row uses. — [sota2 / Wizwand ILDC_single leaderboard](https://sota2.com/research/sota/case-decision-prediction-on-ildc-single)
- **Newer Indian LJP work.**
  - PredEx: explanations with LLMs. — [PredEx, arXiv 2406.04136](https://arxiv.org/html/2406.04136v1)
  - NyayaAnumana / INLegalLlama (COLING 2025): about 90% F1, on a larger and different corpus. — [arXiv 2412.08385](https://arxiv.org/html/2412.08385v1)
  - NyayaRAG (2025): RAG-based realistic LJP. — [arXiv 2508.00709](https://arxiv.org/html/2508.00709v3)
  - LLM-era realistic-scenario LJP (2024), with GPT-3.5 best. — [arXiv 2410.10542](https://arxiv.org/html/2410.10542v1)
- **Selective prediction for legal outcome classification** (ECtHR; domain pre-training aids calibration, MC-dropout is reliable). The project cites it. — [Findings EMNLP 2024](https://aclanthology.org/2024.findings-emnlp.208/); [arXiv 2409.18645](https://arxiv.org/abs/2409.18645)
- **Concept-level explainability is weakly grounded.** Erasing legal concepts from ECtHR models barely hurts performance, and the authors conclude the models are "not reliably grounded in legal reasoning". This is closely related to the project's C3 finding and **is not currently cited** in `paper/refs.bib`. — [Staliunaite, Valvoda, Satoh, NLLP 2024](https://aclanthology.org/2024.nllp-1.20/)
- **Other related work.** AnnoCaseLaw (2025) offers expert concept annotations for explainable LJP (a concept-identification task), and causal legal-factor graphs have been used for LJP (2026). Neither is cited in the draft. — [arXiv 2503.00128](https://arxiv.org/abs/2503.00128v1); [arXiv 2603.11446](https://arxiv.org/pdf/2603.11446v1)
- **Search result.** A search for "concept bottleneck legal judgment prediction" found no paper that combines a CBM with LJP. — [search results summarised above](https://arxiv.org/abs/2503.00128v1)
- **Prior fuzzy legal models** use small private datasets: Mukhopadhyay et al. 2025 (Applied Soft Computing, 185 IP cases, TF-IDF keywords), Bagherian 2021 and Hudon 2025. — `paper/refs.bib`; `paper/main.tex` (Related Work)

### Inferences
- **Strongest novelty claims:**
  - (a) The first fuzzy, linguistic, rule-based concept-bottleneck model on a public Indian LJP benchmark, with abstention.
  - (b) The data-integrity findings: dev ⊇ test in the IL-TUR release, the text corruption and the near-duplicates. These are useful to the community regardless of venue and arguably deserve a short standalone NLLP-style note or a GitHub issue to IL-TUR.
  - (c) The empirical result that graded memberships improve risk-coverage ranking at equal accuracy.
- **Weakest:**
  - C2 (typed abstention) is a null result.
  - The binary-equivalence proposition is elementary, and reviewers may call it trivial.
  - Proposition 1 is standard for strong partitions with product t-norms.
- **Missing citations.** Reviewers in LJP would expect NLLP 2024 concept-erasure, AnnoCaseLaw and possibly Valvoda et al.'s work on legal outcome prediction explainability.

### Gaps
- I could not independently verify two cited items: `phukon2026nyaya` (NeurIPS 2026 WiML poster) and CLMN (arXiv 2510.10063 v2, 2026). Both postdate my training data and I did not fetch them. The authors should check both links.
- I could not confirm whether the IL-TUR `multi_dev` also contains test documents. If it does, published IL-TUR CJPE numbers could be affected. Checking this would strengthen the data contribution considerably.

## How do the results compare with SOTA, and are the baselines adequate?

### Takeaway
The headline accuracy (63.3%) is about 13 points below the published ILDC_single XLNet+BiGRU (about 76%) and well below IL-TUR's 81% macro-F1 (trained on multi). The project's own transformer baseline (InLegalBERT on the last 512 tokens, 68.6–69.3%) is noticeably weaker than published hierarchical models. Reviewers will flag it as under-strength.

### Cited Findings
- **Comparison table.** The project lists XLNet+BiGRU at 77.8% (ILDC_multi) as "not directly comparable". — `paper/tables/T2_main.tex`
- **Published ILDC_single scores.** Published accuracy on ILDC_single is 76.32 (XLNet+BiGRU) and BERT+BiGRU is 63.89. — [sota2 leaderboard](https://sota2.com/research/sota/case-decision-prediction-on-ildc-single)
- **Hierarchical vs flat.** IL-TUR states that hierarchical chunk-encoding models outperform last-512-token models. — [IL-TUR](https://arxiv.org/html/2407.05399v2)
- **The project's InLegalBERT.**
  - Training: last 512 tokens, 3 epochs (6 in P9).
  - Bias: it predicts "accepted" for 28.7% of cases (35–41% in P9) on a balanced test set.
  - Calibration: ECE 0.21–0.25.

  These are signs of an imperfectly tuned baseline, although the gap still favours BERT. — `paper/numbers.tex` (`\BertPredAcc`, `\BertSix*`)
- **Mitigating evidence.**
  - Classical and concept baselines are numerous and dev-tuned.
  - Matched-complexity CART and LR comparisons exist.
  - The keyword-FDT reproduces the prior fuzzy-legal input design.
  - A permutation null (48.8% mean) rules out pipeline leakage.

  — `paper/numbers.tex`; `results/posthoc_permutation.csv`

### Inferences
- The paper does not claim SOTA, which is appropriate. Still, a reviewer will ask why the published ILDC_single number (about 76%) is absent from the table, and why no hierarchical transformer was run.
- The concept-ceiling argument is useful: C13 alone gives 63%, and G1 is near chance. But it also tells reviewers that the fuzzy model cannot be the reason to use this pipeline for accuracy.
- Worth adding:
  - A hierarchical InLegalBERT+BiGRU on ILDC_single, or at least the published single-split number.
  - A hybrid such as concepts plus BERT, or FDT abstention over BERT.

### Gaps
- I could not read the original ILDC PDF tables: the binary text could not be extracted. Whether the 76.32 figure is trained on ILDC_single needs confirmation from Table 3 of Malik et al. 2021.

## Methodological rigor

### Takeaway
Rigor and transparency are well above the typical IEEE-conference norm:
- pre-registered hypotheses with Holm correction;
- a single locked test run;
- frozen concepts (SHA);
- provenance-stamped CSVs;
- post-hoc analyses labelled as such, with a plan committed before they ran;
- leakage and permutation audits;
- 5×2cv;
- disclosed deviations.

The weaknesses are a single dataset and split, author-defined concepts with 63% spot-check precision and no gold labels, a pre-registration that was not git-committed before the test run, one logged test rerun, and positive fuzzy results that are post-hoc only.

### Cited Findings
- **Integrity rules.** A test-label lock, a test set evaluated once, pre-registration and post-hoc labelling are enforced in code and tests. — `README.md` (Integrity rules); `tests/test_no_test_leak.py`
- **Hypotheses.** Eight registered hypotheses with exact McNemar or paired-bootstrap tests (B = 10,000) and Holm correction. Outcomes:
  - Supported: H2 (non-inferiority to RF), H5 (BERT > FDT), H6 (G2 concepts matter).
  - Not supported or null: H1 (fuzzy > CART), H3 (typed abstention), H4 (AURC vs LR), H7 and H7b (alignment; H7 is saturated, since the expert union covers 92.9% of sentences).

  — `docs/preregistration.md`; `paper/numbers.tex` (`\HypH*`, `\AlignAnyBase`)
- **Protocol deviations, disclosed in the paper.**
  - The pre-registration STATUS line was set just before the test run and git-committed only afterwards.
  - The test run was repeated once because the InLegalBERT outputs were missing.
  - Script 12 was stale after the rerun; this was found and fixed in the audit.

  — `docs/decisions.md` (Test-run record); `paper/main.tex` (Statistics and protocol)
- **Ablations.** The ablation models were refit without the dev-selected pruning (9 leaves vs 7), as disclosed. — `docs/decisions.md`
- **Seeds and stability.**
  - InLegalBERT uses 3 seeds.
  - The FDT is deterministic, and stability comes from repeated 5-fold CV. FDT macro-F1 is 66.0±1.3 vs sparse LR 67.0±1.2 (5×2cv p = 0.026, LR better) and CART 66.2±1.0.

  — `paper/numbers.tex` (`\CVF*`, `\FiveTwoP*`)
- **Concept quality.** Spot-check precision is 63%, and six concepts are weak (≤ 0.3). — `docs/decisions.md` (24 Nov)
- **Ethics and limitations.** The paper has explicit construct, internal, external and conclusion validity paragraphs, plus a licence note (CC-BY-NC-SA-4.0). — `paper/main.tex` (Discussion and Limitations)

### Inferences
- **Strengths.** Rigor is the paper's strongest selling point and should be foregrounded. Few LJP papers pre-register or audit splits.
- **Weaknesses a reviewer will notice:**
  - The 5×2cv shows sparse LR significantly *better* than the FDT in CV.
  - The only supported "fuzzy helps" evidence (AURC vs crisp) is post-hoc.
  - The FDT's AURC equals sparse LR and HistGB (0.283–0.287), so fuzziness helps relative to its own crisp version, not relative to other probabilistic concept models.
- **Disclosure.** The candid protocol disclosures are honest, but at a double-blind venue some reviewers may read them as sloppiness. Keep them concise.

### Gaps
- None material beyond the external checks listed above.

## Is the draft in IEEE format and within the page limits?

### Takeaway
The draft uses IEEEtran conference format and targets FUZZ-IEEE 2027. It is very likely over the 6-page limit as drafted, it includes an appendix in the same file, and it is not yet anonymised or finalised. Several submission blockers remain.

### Cited Findings
- **Class and target.** `\documentclass[conference]{IEEEtran}`; the header comment says "Draft for FUZZ-IEEE 2027 … 6 pages + references". — `paper/main.tex`
- **FUZZ-IEEE 2025 rules.**
  - Up to 6 pages *including* figures, tables and references.
  - Up to 2 extra pages at €125 per page.
  - Double-blind review; IEEE PDF eXpress.

  — [FUZZ-IEEE 2025 author instructions](https://fuzzieee2025.conf.lip6.fr/author-instructions/)
- **WCCI 2026 rules.** "Up to 6 pages, including references and any appendices", with up to 2 extra pages (8 maximum) at a charge. Double-blind; formatting deviations may be desk-rejected. — [WCCI 2026 information for authors](https://attend.ieee.org/wcci-2026/information-for-authors)
- **FUZZ-IEEE 2027 dates.** Sydney, 10–13 July 2027; submission 15 Jan 2027; notification 1 Apr 2027. This comes from an aggregator and is not yet confirmed officially. — [BERI event listing](https://www.beri.net/events/fuzz-ieee-2027)
- **Draft size.**
  - About 2,600 words of body text.
  - Four `table*` two-column tables (T2, T4, T8, T9) and four or more single-column tables (T1, T10, T6, T11) in the main body.
  - One main figure.
  - About 30 references.
  - A `\clearpage\appendices` supplementary section (T3, T3b, T5, T7, two figures) in the same file.

  — `paper/main.tex`; `paper/tables/*.tex`; `paper/refs.bib`
- **Open blockers.**
  - Author and affiliation placeholders (`\TODO`).
  - Code URL is a TODO.
  - P9 results are not in the text.
  - Not yet compiled.

  — `paper/main.tex`; memory note `audit-2026-11-28.md`

### Inferences
- **Estimated length.** My rough estimate is 7–8 pages with references and without the appendix: about 3 pages of text, about 1.5 pages of wide tables, about 1 page of small tables, the figure, and about 0.75 pages of references. The authors need to cut to 6, or pay for 1–2 extra pages.
- **Appendix.** WCCI-style rules count appendices, so the appendix must move to a separate supplement (if allowed) or be cut.
- **Anonymisation.** The code-availability section, author block and any repository URL must be anonymised.
- **Writing quality.** The writing is dense but clear and well organised (Contributions C1–C3, validity sections). The abstract is long and leads with negatives, so a reframe toward the positive takeaways would help.
- **Table load.** There are too many tables for 6 pages. Consider merging T6 and T11 (leakage and dominance), moving T8 and T9 to the supplement, and shortening T2.

### Gaps
- The exact FUZZ-IEEE 2027 page rules are not yet published (no official CFP found).

## What do IEEE conferences of different tiers expect?

### Takeaway
- **FUZZ-IEEE (flagship IEEE CIS):** moderately selective. It values fuzzy-method contribution and sound experiments. This project fits topically and is a plausible but borderline accept.
- **IJCNN:** a weaker topical fit.
- **Mid-tier or regional IEEE conferences** (IEEE SMC, TENCON, INDICON, etc.): it would very likely be accepted after trimming.
- **Small IEEE-sponsored Indian conferences:** these would accept it easily, but would undersell it.

### Cited Findings
- **Acceptance data.**
  - I found no official FUZZ-IEEE acceptance-rate statistics. — searches above; [FUZZ-IEEE 2025 site](https://fuzzieee2025.conf.lip6.fr/)
  - Sister WCCI conference IEEE CEC: 53% in 2024 (665 submitted / 350 accepted) and 38% in 2026 (625/235), per a third-party list that "may contain errors". This is a proxy only. — [Tanabe EC conference list](https://ryojitanabe.github.io/ecconf)
  - INDICON 2009 reported a 17.86% acceptance ratio (926 unique papers). This is old and may not reflect current practice. — [INDICON 2009 results](https://ewh.ieee.org/r10/gujarat/indicon2009/results.html)
  - TENCON is ranked ICORE C, and its historical acceptance rates are not public. — [search summary, myhuiban listing](https://www.myhuiban.com/conference/2244?lang=en-us)
- **FUZZ-IEEE review process.** Double-blind, with IEEE CrossCheck plagiarism screening. — [FUZZ-IEEE 2025 author instructions](https://fuzzieee2025.conf.lip6.fr/author-instructions/)

### Inferences
- **FUZZ-IEEE 2027 (submission about 15 Jan 2027).** The best venue fit.
  - Reviewers in fuzzy systems will value the FDT with Ruspini partitions, the propositions, membership-based abstention, the fuzzy-vs-crisp AURC result and the large public-dataset evaluation. Prior fuzzy legal work uses 185 private cases.
  - They will criticise:
    - no accuracy gain from fuzziness (H1 not supported);
    - a rule base that collapses to one concept;
    - null typed abstention;
    - weak novelty of the propositions;
    - length.
  - My estimate is a borderline-to-probable accept (weak accept) if the paper is trimmed to page limits and leads with the positive results.
  - This is a judgment, not a measured probability.
- **IJCNN / ICASSP-type flagships.** Weaker fit (no neural or signal-processing novelty). Acceptance is less likely than at FUZZ-IEEE.
- **IEEE SMC, ICTAI-like mid-tier, TENCON, INDICON.** Likely accept given the rigor, but they reach a smaller audience and carry less prestige.
- **Non-IEEE alternatives worth weighing.** The data-integrity and audit content suits ACL NLLP workshop or JURIX/ICAIL (legal AI) better than any IEEE venue. A split option: the fuzzy paper to FUZZ-IEEE plus a short data-issues note to NLLP, without dual-submission overlap.

### Gaps
- There are no official acceptance rates for FUZZ-IEEE or IJCNN, and the estimates above are inferred.

## Verdict and prioritized gaps to fix before submission

### Takeaway
The work is suitable for FUZZ-IEEE 2027, the right IEEE tier and venue. It is a borderline-positive submission whose strength is rigor and diagnostic honesty, not performance. It is not ready today: it needs trimming to length, anonymisation, P9 integration and a stronger transformer comparison. For mid-tier or regional IEEE conferences it is already above the typical bar.

### Cited Findings
- Evidence for every point below is in the sections above. — `paper/main.tex`; `paper/numbers.tex`; `docs/decisions.md`

### Inferences (prioritised fix list)
1. **Fit the page limit (blocker).** Compile on Overleaf and cut to 6 pages (or budget for 1–2 paid extra pages). Move the appendix tables and figures out of the main PDF or drop them, and merge or slim the tables (T2, T4, T8 and T9 are full width).
2. **Anonymise (blocker).** Remove author placeholders and the code URL, and replace them with an anonymous repository link (e.g. anonymous.4open.science).
3. **Integrate the P9 results.** Use the 6-epoch InLegalBERT numbers (`\BertSix*`) in the text and table, and remove the "lower bound" claim, since best epochs of 5, 4 and 4 now show it was not binding.
4. **Strengthen the transformer comparison.** Report the published ILDC_single XLNet+BiGRU (about 76% accuracy, to be confirmed in Malik et al. Table 3) in T2. Ideally, also run a hierarchical InLegalBERT+BiGRU, or explain why not. This preempts the "weak baseline" critique.
5. **Lead with the positive fuzzy result.** Graded memberships give a better AURC than crisp at equal accuracy. Consider testing it more robustly: across seeds or folds via CV, and against other smooth concept models (LR/HGB have AURC equal to the FDT's, so be precise about the claim).
6. **Add a hybrid experiment** (optional but high value): FDT membership-based abstention or concepts combined with InLegalBERT. This would show that the fuzzy layer adds something to a strong model.
7. **Add missing related work.** Cite the NLLP 2024 concept-erasure study (Staliunaite et al.), AnnoCaseLaw, and recent Indian LJP work (NyayaAnumana/INLegalLlama, NyayaRAG). Verify the 2026 citations (`phukon2026nyaya`, CLMN).
8. **Strengthen the data contribution.** Check whether IL-TUR `multi_dev` and test overlap as well. Consider notifying the IL-TUR maintainers and citing the issue.
9. **Address concept validity.** At 63% spot-check precision and with no gold labels, even a small second-annotator agreement study (e.g. 100 sentences, Cohen's κ) would help.
10. **Tone and novelty wording.** Present Propositions 1 and 2 as supporting facts, not contributions. Shorten the protocol-deviation paragraph.
11. **Confirm the 2027 rules.** Check the FUZZ-IEEE 2027 CFP (deadline reported as 15 Jan 2027 by an aggregator), the page and fee rules, and the special-session options (e.g. fuzzy ML or explainable AI sessions).

### Gaps
- Acceptance-likelihood statements are reviewer-style judgments. No public FUZZ-IEEE acceptance statistics were found.
