# Legal-NLP and data additions that would strengthen the FUZZ-IEEE 2027 paper

Researched 1 Dec 2026 against primary sources (ACL Anthology, arXiv, HuggingFace dataset cards, GitHub READMEs). Deadline 15 Jan 2027, so about 6.5 weeks. Prior work in `reports/IEEE conference fit and deadlines.md` is not repeated. Items marked **[UNVERIFIED]** could not be confirmed from a primary source in this session.

## Takeaway

1. **Two of the three data defects are not fully novel, and the audit should be re-framed.** The "co."/"no." to "company"/"number" substitution was already reported in print by NyayaAnumana (COLING 2025, Sec. 8.1), together with "unremoved results" (decision text left in documents). The `single_dev` contains test defect and the 40 near-duplicates have no public report that I could find. The paper should cite NyayaAnumana for the substitution and claim only the quantification, the deterministic repair and the effect on NLI/negation.
2. **The strongest reviewer objection is "this is categorisation, not prediction", and the literature already says so.** Medvedeva and McBride (NLLP 2023) name ILDC CJPE, LexGLUE ECHR and CAIL2018 as benchmarks "of little or no assistance" for predicting future judgments, and cite a drop from F1 0.92 to 0.64 on ECtHR when the input was facts available before the decision. The draft's own finding (C13 "court finds error below" carries the signal) is consistent with that critique. Pre-empt it with a facts-only experiment and a temporal, facts-only external test.
3. **Public facts-only data exist and are usable.** FIRAC-APPEALS (NLLP 2026, CC-BY-4.0) gives LLM-neutralised "pre-decision" Facts plus outcome labels for 1,441 Supreme Court test cases dated July 2024 to May 2026, which cannot overlap ILDC (ILDC ends April 2020). TathyaNyaya has expert-annotated facts but I could not find a download link.
4. **Open 7-8B LLMs are plausible NLI replacements for concept scoring, but nobody has shown they beat NLI at precision above 63% for legal concepts.** Treat it as an experiment with a human-validated precision readout, not a promise.
5. **Closest competitors do not undercut the fuzzy contribution.** NyayaReasoner (WiML poster, NeurIPS 2026) and Santra et al. (2026 preprint) both do abstention on Indian Supreme Court data, but with LLM reasoning/internal-state detectors, not linguistic fuzzy rules. Cite and differentiate; the "first interpretable concept-fuzzy model with abstention on ILDC" claim still stands, with the wording "first fuzzy / concept-bottleneck" rather than "first abstention".

## Q1. Facts-only / pre-decision inputs aligned with ILDC

### What exists

| Resource | What it gives | Aligned to ILDC? | Licence / access | Source |
|---|---|---|---|---|
| Nigam and Deroy, "Fact-based Court Judgment Prediction" (FIRE 2023 extended abstract) | Facts-only and facts+ruling-of-lower-court inputs, built on ILDC with a rhetorical-role classifier and DELSumm. XLNet on facts only: F1 about 0.57 to 0.62; facts + lower-court ruling about 0.64; versus 0.778 hierarchical XLNet on full text. (Table rows are partly garbled in the PDF text layer, so quote the range, not single cells.) | Yes, it is ILDC itself, but they did not release a facts-only split that I could find **[UNVERIFIED]** | n/a | https://arxiv.org/abs/2311.13350 |
| FIRAC-APPEALS (Borcin and Jose, NLLP 2026) | 45,020 Indian Supreme Court and IN-Abs appeals with machine-generated (Qwen3.6-27B) FIRAC briefs. "Facts" is prompted as neutral pre-decision material that excludes holdings, reasoning and outcomes. Outcome label allowed/dismissed/other. Supreme Court split is temporal: train before 1 Jul 2024 (36,453), test 3 Jul 2024 to 4 May 2026 (1,441). Binary facts-only LJP baselines in its Table 9: Supreme Court test n=1,356, majority-class accuracy .749, TF-IDF+LR macro-F1 .629, InLegalBERT macro-F1 .700 | No. Source is `vanga/indian-supreme-court-judgments` plus IN-Abs, not ILDC. By date, the SC test cannot overlap ILDC (ILDC covers 1947 to April 2020) | CC-BY-4.0, public on HuggingFace, no gating | Glasgow eprint https://eprints.gla.ac.uk/396319/ (NLLP 2026 proceedings pp. 420-431; Anthology URL not retrieved), dataset https://huggingface.co/datasets/mborcin/firac-appeals, code https://github.com/MartinBorcin/firac-appeals-repro |
| TathyaNyaya (Nigam et al., Findings IJCNLP-AACL 2025) | NyayaFacts (expert-annotated facts; Table 1 reports NyayaFacts train, validation and test subsets of roughly 0.5k to 2.4k documents, but the extracted table is garbled so I give no exact counts), NyayaScrape (automatic fact segmentation, 13,629 train documents in the multi setting), NyayaSimplify, NyayaFilter. About 16,000 SC and High Court judgments from IndianKanoon | Not stated | Paper says dataset on GitHub ("TathyaNyaya-and-FactLegalLlama"); I found no URL and no licence **[UNVERIFIED]** | https://arxiv.org/abs/2504.04737 |
| PredEx (Nigam et al., 2024) | 15,222 SC and High Court cases with expert-annotated explanations and outcome labels (12,178 train / 3,044 test). Inputs are full case text, not facts only; the paper states cases with hard-to-find final decision segments were removed | Source is IndianKanoon; overlap with ILDC not stated | apache-2.0 on HF, no gating | https://arxiv.org/abs/2406.04136, https://huggingface.co/datasets/L-NLProc/PredEx |
| NyayaAnumana (COLING 2025) | 702,945 preprocessed cases (SC, HC, tribunal, district); binary and ternary labels; "single"/"multi" splits | Evaluates on ILDC test; says ILDC has "unremoved results" and regex corruption | Access page returned HTTP 401 for me; licence **[UNVERIFIED]** | https://aclanthology.org/2025.coling-main.738/, https://arxiv.org/abs/2412.08385 |

### Rhetorical-role (RR) segmentation to restrict concept scoring

- **Malik et al. 2022 (NLLP @ EMNLP)** annotated 13 fine-grained roles (FAC, ARG, PRE, STA, ROD, RLC, RPC and others) on Income Tax and Competition Law documents from SC, High Courts and tribunals, not on ILDC; Fleiss kappa 0.65 (IT) and 0.87 (CL); data and code at the Exploration-Lab GitHub repo, README says CC-BY-NC 4.0 but the sidebar also lists GPL-3.0, so the LICENSE file must be checked. https://arxiv.org/abs/2112.01836, https://github.com/Exploration-Lab/Rhetorical-Roles
- The same paper shows RR helps ILDC-style prediction only a little: BERT-ILDC (last 512 tokens) F1 0.55 versus 0.58 when given gold ROD+RPC sentences, on 84 IT/CL cases (arXiv 2112.01836, Sec. 5.1, Table 7). This is evidence that predicted RR on ILDC would be a weak, noisy filter.
- **IL-TUR RR task** reuses that same dataset (21,184 sentences from banking/competition law, 80/10/10 split by document), so there is still no RR gold on ILDC-style criminal, service and tax appeals. https://arxiv.org/html/2407.05399v2 (Appendix A.2). The main-table score I saw was 69.01% mF1 (which model is **[UNVERIFIED]**).
- **LegalEval SemEval-2023 Task 6** adds an RR corpus of about 265 documents and 26,304 sentences (70/10/20 split). The task paper gives no dataset licence on its arXiv page. https://arxiv.org/abs/2304.09548

**Feasibility.** A tagger trained on IT/CL or LegalEval data will see domain shift on ILDC, so a pure tagger approach is risky. Two cheaper routes, in order:

1. **Position/section heuristic plus LLM tagging.** Your own result already shows the signal sits in the second half of the judgment. Restrict concept scoring to sentences before the first "We have heard ..." / "analysis" marker (or to the first N% of sentences) and, in parallel, ask Qwen3-8B (Apache-2.0, https://huggingface.co/Qwen/Qwen3-8B) to label each sentence FACTS / ARGUMENTS / LOWER-COURT-RULING / COURT-ANALYSIS. Validate the LLM tagger on about 100 hand-labelled sentences. Report concept accuracy under each restriction.
2. **Apply the frozen pipeline to FIRAC-APPEALS Facts.** No training, only inference on 1,441 test cases, plus a 100-case manual check that the Facts contain no outcome cues. Caveats: labels and Facts are both Qwen-generated and the paper itself says "cannot apportion performance between substantive fact-pattern reasoning and shortcuts"; test is 75% allowed (1,015 of 1,356), so report balanced accuracy and macro-F1, not accuracy.

**What it defuses.** "This is retrospective classification of a finished judgment, not forecasting." Expectation, from the prior facts-only results above, is accuracy near 55-62% for ILDC facts-only inputs; a fuzzy tree that stays near that range, with the C13 concept dropping out, would make the dominance finding a clean ablation rather than a weakness.

**Effort.** 1 to 1.5 weeks.

## Q2. Second dataset or court for external validity

| Candidate | Size / input | Licence | Port cost for 16 concepts | Known leakage / validity issues |
|---|---|---|---|---|
| **IL-TUR ILDC_multi** (`multi_train` about 32k) | Same full-judgment inputs, label = accepted if any appeal accepted. Test set is the same 1,517 as single | cc-by-nc-sa-4.0, gated | Near zero: same concepts, same pipeline. But the test set is shared with ILDC_single, so it is a scale/robustness check, not external validity | Same text artefacts as single (reported in NyayaAnumana). The ILDC paper says validation and test sets are the same for multi and single |
| **FIRAC-APPEALS SC test** (1,441, July 2024 to May 2026) | Facts-only (LLM-neutralised) | CC-BY-4.0 | Low: apply frozen pipeline; only the 12 G1 case-profile concepts are meaningful on facts, the 4 court-reasoning concepts G2 are not applicable | Labels LLM-derived; label shift to 70% allowed; authors list "paraphrase-level train-test deduplication" as future work |
| **ECtHR (LexGLUE ECtHR-A/B)** | 11,000 cases (9,000/1,000/1,000), input is the Facts paragraphs, labels are articles violated (A) or considered (B) over 10 articles | cc-by-4.0 | Medium to high: need to collapse to a binary target (for example any violation, or Article 6 only), redefine 12 case-profile concepts for ECtHR facts, and drop the court-reasoning group because the input contains only facts. About 1.5 to 2 weeks | Facts are extracted from the final judgment, so written after the decision. Medvedeva and McBride report F1 0.92 on judgment-derived facts versus 0.64 on facts available before the decision (Hierarchical BERT, citing Medvedeva et al. 2021). Staliunaite et al. (NLLP 2024) show concept erasure barely changes ECtHR outcome models. Expert concept annotations exist (Mumford et al. 2023, 735 Article 6 cases; Habernal et al. 2023, 373 decisions on Articles 3, 7, 8) which would allow a real concept-validity check |
| **Swiss Judgment Prediction** | About 85k Federal Supreme Court cases, German/French/Italian, input `facts`, binary dismissal/approval | Card tags cc-by-sa-4.0 but text says CC-BY-4.0 (inconsistent) | High: multilingual NLI, three languages | Card documents no leakage analysis **[UNVERIFIED for leakage]** |
| **CAIL2018** | Chinese fact descriptions | **[UNVERIFIED]** | High: Chinese NLI and concepts | Listed by Medvedeva and McBride among benchmarks whose facts come from judgments |
| **AnnoCaseLaw** | 471 US civil-negligence opinions, more than 12,000 expert highlights (Facts, Outcome, Application of Law to Facts, Procedural History, Precedents) | Paper CC-BY-4.0; dataset licence and link not on the arXiv page **[UNVERIFIED]** | Not an outcome benchmark at n=471; useful only as a source of expert segment labels | Not assessed |

**Recommendation.** For 6 weeks, do FIRAC-APPEALS (cheap, temporal, public, facts-only) and optionally ECtHR Article 6 only if time remains. Do not attempt CAIL or Swiss. Do not pitch ILDC_multi as external validity.

Sources: https://huggingface.co/datasets/coastalcph/lex_glue, https://huggingface.co/datasets/rcds/swiss_judgment_prediction, https://arxiv.org/abs/2503.00128, https://aclanthology.org/2023.nllp-1.9/ (Medvedeva and McBride, Sec. 3 and 6), https://aclanthology.org/2024.nllp-1.20/ (Staliunaite et al.), https://arxiv.org/abs/2409.18645 (Santosh et al., selective prediction on ECtHR, EMNLP Findings).

**What it defuses.** "Single dataset, single court" and "IL-TUR is contaminated". **Effort.** FIRAC 3 to 5 days; ECtHR 2 weeks.

## Q3. Do IL-TUR splits have other overlap, and has anyone else reported the defects?

### Splits

- ILDC paper (ACL 2021), Table 1: ILDC_multi 32,305 train / 994 validation / 1,517 test; ILDC_single 5,082 train; and "validation and test sets are the same for both ILDC_multi and ILDC_single". https://aclanthology.org/2021.acl-long.313/ (PDF text, Table 1 and Sec. 3). The IL-TUR paper Table 10 lists the same 994 / 1,517 (garbled in extraction).
- HuggingFace card for `Exploration-Lab/IL-TUR` (cjpe): `single_train` about 5k, `single_dev` about 2.5k, `multi_train` about 32k, `multi_dev` about 1k, `test` about 1.5k (single test for both settings), `expert` 56. cc-by-nc-sa-4.0, gated. The card says nothing about overlap. https://huggingface.co/datasets/Exploration-Lab/IL-TUR
- This matches the project's own audit: `single_dev` 2,511 = 994 + 1,517.
- **`multi_dev` vs test: I could not test it.** The HuggingFace token on this machine has expired (API returned "OAuth token has expired"). **[UNVERIFIED]**. **Inference, not evidence:** because the ILDC paper says dev and test are shared across single and multi, and the card lists `multi_dev` at about 1k, `multi_dev` is most likely the clean 994-document original dev set, and the defect is a packaging error specific to `single_dev`. To check, with a fresh token and `huggingface_hub` installed: download `cjpe/multi_dev-*.parquet` and `cjpe/test-*.parquet`, compare ids and SHA-256 of normalised text, and also compare `multi_dev` to `single_dev` minus test. Ten lines, about 5 minutes.

### Has anyone reported the defects?

| Defect | Publicly reported? | Evidence |
|---|---|---|
| "co." to "company", "no." to "number" regex corruption | **Yes, partly.** NyayaAnumana (COLING 2025) Sec. 8.1: "multiple inconsistencies in the ILDC dataset ... unremoved results and significant preprocessing errors", with examples "companycerned", "companysider", "numbertion", "caused by regex-based transformations ... replacing 'co.' with 'company' and 'no.' with 'number'". They used it to explain a performance drop on ILDC, and did not repair it or measure effect on negation | https://arxiv.org/abs/2412.08385 (text read from PDF) and https://aclanthology.org/2025.coling-main.738/ |
| Residual outcome text in ILDC documents ("unremoved results") | Mentioned in the same paragraph, not quantified | same |
| `single_dev` on HuggingFace contains the whole test set | **Not found.** HF discussions on the dataset: #1 bot parquet conversion, #3 and #4 access requests, one closed untitled thread. GitHub `Exploration-Lab/IL-TUR` issues: 0 open (closed not visible to me). Two web searches found nothing | https://huggingface.co/datasets/Exploration-Lab/IL-TUR/discussions, https://github.com/Exploration-Lab/IL-TUR/issues |
| 40 test near-duplicates of train | **Not found** | same searches; FIRAC-APPEALS lists paraphrase-level deduplication as future work for itself |
| Facts/judgment-derived inputs are not forecasting | Yes (general) | Medvedeva and McBride 2023 |

**Implication.** Lead with what is new: (a) the `single_dev` packaging defect with an exact count (1,517 ids and texts identical), (b) the 40 near-duplicates and the dedup result (TF-IDF+LR and fuzzy tree tie at 63.5%), (c) quantification of the substitution (about 443k "company" prefix hits in train) and its repair with measured effect on NLI. Cite NyayaAnumana for first mention of the substitution. Notifying the IL-TUR maintainers via a GitHub issue before submission is cheap and lets you cite a dated report. Note that this also means published IL-TUR leaderboard numbers are only affected if someone selected on `single_dev`; I found no evidence either way **[UNVERIFIED]**.

## Q4. LLM-based concept scoring

### Primary references

| Paper | What it does | Relevance |
|---|---|---|
| Ludan et al., Text Bottleneck Models, arXiv 2310.19660 (preprint, v2 Apr 2024) | LLM (GPT-4) generates concepts and measures each concept zero-shot by prompting a yes/no-style question; linear head on the scores; 12 datasets; rivals few-shot GPT-4 and fine-tuned DeBERTa. Human check: median exact-match accuracy 0.893 and correlation 0.814 on CEBaB (easy concepts) but median accuracy 0.549 and correlation 0.317 on Fake News (hard concepts, e.g. "Fact Checking") | Direct template for LLM concept scoring and for reporting machine-human agreement per concept. Warns that abstract legal concepts may behave like Fake News concepts |
| Tan et al., Interpreting Pretrained LMs via Concept Bottlenecks (C3M), PAKDD 2024 best paper; arXiv 2311.05014 | ChatGPT proposes concepts and gives noisy pseudo-labels; concept-level mixup for robustness | Supports using noisy LLM concept labels, but shows noise needs handling |
| Sun et al., Crafting LLMs for Enhanced Interpretability / Concept Bottleneck LLMs, arXiv 2407.04307 (ICLR 2025 per search snippet, **[UNVERIFIED]**) | Concept scores from sentence-embedding similarity (all-mpnet-base-v2), then Automatic Concept Correction using ChatGPT; explicitly contrasts with NLI zero-shot which needs m*k inferences | Shows that your retrieval-then-NLI design is the expensive but conventional choice; embedding-only scoring is the cheap baseline |
| Debole et al., If Concept Bottlenecks are the Question, are Foundation Models the Answer?, arXiv 2504.19774 | Foundation-model concept labels can differ markedly from expert annotation, and concept accuracy and concept quality are not strongly correlated | Cautionary; supports reporting a human-validated precision and a leakage check (do concepts encode the label?) |
| Santra, Datta, Ghosh, arXiv 2606.20929 (IIT Kharagpur, 2026 preprint) | Zero-shot Llama-3.1-8B, Mistral-7B and Qwen2.5-7B on ILDC_single and ECHR: accuracy about 54 to 61%. Their ILDC description ("bail prediction") is wrong, but the numbers are for ILDC_single | Zero-shot outcome prediction by 7-8B models is no better than your 63.3%. So use the LLM as a concept scorer over retrieved evidence, not as the predictor |

**No paper I found applies concept bottlenecks with LLM scoring to legal judgment prediction.** A web search (extended mode) returned nothing for that combination; related neuro-symbolic LJP work exists for Chinese civil cases (Artificial Intelligence and Law 2025, https://link.springer.com/article/10.1007/s10506-025-09433-1; I read only the snippet) **[UNVERIFIED]**.

### Feasibility within compute

- Open models: Qwen3-8B (Apache-2.0, 8.2B params, 32k context) or Llama-3.1-8B-Instruct (Llama community licence). Use log-probability of "Yes"/"No" for a concept question over the top-k retrieved evidence sentences, which keeps the fuzzy-membership inputs continuous.
- My estimate (not measured): 7,588 documents x 16 concepts is about 121k prompts of about 400 tokens, so about 50M prompt tokens. With vLLM and a 4-bit or BF16 8B model on one A100 this is on the order of 1 to 2 hours; on a free-tier T4 probably 6 to 12 hours. Restrict to dev + test (2,511 docs, about 40k prompts) for the first pass and score train only if the dev gain is real.
- **Honesty requirement.** Concept definitions are frozen and pre-registered. Swapping the scorer must be reported as a post-hoc / exploratory deviation, with prompts chosen on dev only. Concept precision must be measured by the same human protocol on the same evidence items for NLI and LLM, so the comparison is paired.
- **Risk.** If the LLM scorer lifts spot-check precision but the tree still collapses onto C13, that is itself informative (the bottleneck is the dataset, not the scorer).

**What it defuses.** "Concept precision is only 63%" and "NLI is a weak scorer". **Effort.** 1.5 to 2 weeks including prompt iteration on dev and the paired human check.

## Q5. Minimal expert / second-annotator validation of concept labels

### What legal-NLP papers report (benchmarks to match or cite)

| Paper | Design | Agreement |
|---|---|---|
| ILDC (Malik et al. 2021) | 5 legal experts, 56 documents (the expert set), predicting outcome; explanations ranked | Fleiss kappa 0.820 across five experts on outcome; pairwise agreement 85.7 to 94.6%; explanation overlap by ROUGE-L between experts 0.61 to 0.87 |
| Rhetorical Roles (Malik et al. 2022) | 3 annotators per domain, majority vote, adjudication by law professors | Fleiss kappa 0.65 (IT), 0.87 (CL); pairwise F1 0.73 / 0.88 |
| TathyaNyaya (2025) | Expert annotation of facts, 50 documents re-annotated by two further annotators | ROUGE/BERTScore overlap only (e.g. ROUGE-L 0.78 to 0.80, BERTScore 0.89 to 0.91); no kappa |
| FIRAC-APPEALS (2026) | 3 legal professionals, 120 cases (30 per subset-outcome cell), 150 annotations, 30 cases double-annotated | Rubric-based, details in paper Sec. 4 |
| Text Bottleneck Models (2023) | Crowd workers re-rate LLM concept values on two datasets | Exact match and Pearson correlation per concept (see Q4) |

URLs: https://aclanthology.org/2021.acl-long.313/, https://arxiv.org/abs/2112.01836, https://arxiv.org/abs/2504.04737, https://eprints.gla.ac.uk/396319/, https://arxiv.org/abs/2310.19660.

### Suggested minimal design (my recommendation, not a literature standard)

- **Unit:** (document, concept, retrieved-evidence snippet, model score bucket) triple. Ask "Does this snippet support the concept being present? yes / no / unclear".
- **Sample:** 150 triples stratified over the 16 concepts and over high/low score, drawn from dev only. A precision estimate of 63% at n=150 has a 95% half-width of about 7.7 points (n=100: about 9.5). That is enough to show whether an LLM scorer's precision is clearly different from NLI's, only if the gap exceeds about 10 points.
- **Annotators:** you plus one independent annotator with legal training (law student or practising lawyer); a third annotator for the 30 to 40 disagreements is optional. Report Cohen's kappa (two raters) with a bootstrap CI, raw agreement and the label distribution; with a binary label and n=150 the kappa standard error is roughly 0.07 to 0.09 **[my approximation]**. Target kappa at or above 0.6, which the RR paper and ILDC place within the range legal annotators achieve on easier categories.
- **Blind** the annotator to the model's score and to the other annotator, and fix an annotation guide with 2 to 3 examples per concept before starting.
- Also report concept-level precision for C13 alone, since it carries the signal.

**What it defuses.** "Concepts are author-defined, unvalidated, and 63% precision means the explanations are unreliable." **Effort.** 3 to 5 days of annotator time if the annotator is recruited this week; this is the cheapest item.

## Q6. Closest competitors with interpretability or abstention on ILDC

| Work | Venue / status | What it claims | Threat to novelty |
|---|---|---|---|
| NyayaReasoner (Phukon and Bohra) | WiML poster, NeurIPS 2026, 8 Dec 2026 (Sydney) | Retrieval-grounded, step-wise ReAct reasoning with a two-tier claim verifier (LLM self-judge or DeBERTa-v3 NLI) and explicit abstention; Llama-3.1-8B + LoRA. Accuracy 82.1% at full coverage and 87.9% at 31.8% coverage, on its own 154-case 2022-2024 sample, not ILDC | Low to moderate. Same words (retrieval, NLI, abstention, Indian Supreme Court) but an LLM-agent pipeline, small own test set, no fuzzy rules. Cite and contrast; do not claim "first abstention for Indian SC prediction". https://neurips.cc/virtual/2026/180761 |
| Santra, Datta, Ghosh | arXiv 2606.20929, 2026 preprint | LLM correctness detector on internal states; "refrain" setting on ILDC_single: for Llama-3.1-8B accuracy 54.8% (LLM only) rising to 84.5% at 43.4% coverage with the best detector | Moderate on the "abstention on ILDC" claim; an LLM-internal-state method, not interpretable. Verify its split and test size before comparing numbers, and note its dataset description is wrong (calls ILDC bail prediction). https://arxiv.org/abs/2606.20929 |
| NyayaRAG (IJCNLP-AACL 2025) | https://aclanthology.org/2025.ijcnlp-long.92 | Facts + statutes + retrieved precedents with LLM prediction and explanation | Low. Explanation by generation, no calibrated abstention |
| NyayaAnumana / INLegalLlama (COLING 2025) | https://aclanthology.org/2025.coling-main.738/ | Largest Indian LJP corpus; about 90% on its own tests; flags ILDC defects | Low on method; important as a cite for the data defect and as an indication that ILDC numbers are hard to compare |
| TathyaNyaya / FactLegalLlama (Findings IJCNLP-AACL 2025) | https://arxiv.org/abs/2504.04737 | Facts-only prediction and generated explanations | Low; supports the "facts-only" next step as an active area |
| PredEx (2024) | https://arxiv.org/abs/2406.04136 | Instruction-tuned LLMs with explanations | Low |
| SemEval-2023 LegalEval Task C (CJPE) | https://arxiv.org/abs/2304.09548 | ILDC-based prediction with sentence-level explanations | Low; explanation by salient sentences, no abstention |
| Santosh et al. (EMNLP Findings 2024) | https://arxiv.org/abs/2409.18645 | First systematic selective prediction study in legal NLP, on ECtHR | Methodological precedent; cite for selective prediction and the risk-coverage framing |
| Staliunaite et al. (NLLP 2024) | https://aclanthology.org/2024.nllp-1.20/ | Concept erasure barely affects ECtHR outcome models (at most 0.26 F1) | Supports your concept-dominance diagnosis; already in the prior report |
| Fuzzy legal prediction elsewhere | Hudon 2025 (Quebec, 176 cases, Frontiers in AI, https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2025.1606250/full); Bagherian-Marandi et al. 2021 (Iran construction disputes, about 60%) | Small private datasets | None on India or ILDC; supports "public benchmark" differentiation. I found no Indian-court fuzzy outcome prediction paper 2024-2026 |

I found no paper that combines concept bottlenecks, fuzzy rules and abstention on ILDC. The searches were not exhaustive (no Semantic Scholar or Google Scholar access).

## Ranked additions (impact x feasibility)

| Rank | Addition | Primary refs | Effort (6 weeks) | Feasibility | Reviewer objection it defuses | Risk |
|---|---|---|---|---|---|---|
| **1** | **Pre-decision test: (a) facts-only / first-segment concept scoring on ILDC with an LLM or heuristic segmenter; (b) apply frozen pipeline to FIRAC-APPEALS SC temporal test (2024-26, CC-BY-4.0)** | Nigam and Deroy 2023 (arXiv 2311.13350); FIRAC-APPEALS (Glasgow eprint 396319, HF `mborcin/firac-appeals`); Medvedeva and McBride 2023 | 1 to 1.5 weeks | High: no training; data public and ungated | "Categorisation not forecasting"; "single dataset"; "IL-TUR contaminated"; turns the C13 dominance into a clean ablation | Facts-only accuracy near chance on FIRAC; label shift (75% allowed) needs balanced metrics; FIRAC labels are LLM-derived. All are reportable as findings if framed correctly |
| **2** | **Independent second-annotator concept validation, n about 150 triples, two raters, Cohen's kappa with CI, per-concept precision incl. C13** | Malik et al. 2021 (Fleiss 0.82), Malik et al. 2022 (0.65 / 0.87), Ludan et al. 2023 | 3 to 5 days annotator time plus 1 day analysis | High: only needs one law-trained annotator | "Concepts unvalidated and author-defined"; "63% precision undermines interpretability" | Kappa may be low for abstract concepts; report honestly with per-concept breakdown |
| **3** | **LLM concept scorer (Qwen3-8B or Llama-3.1-8B, Yes/No log-probs over retrieved evidence), paired against NLI using the human labels from item 2** | Ludan et al. 2023; Tan et al. 2024; Sun et al. 2024; Debole et al. 2025; Santra et al. 2026 | 1.5 to 2 weeks | Medium: needs GPU hours and a documented pre-registration deviation | "Weak NLI scorer", "63% precision" | May not raise precision; deviates from pre-registration; reported as exploratory |
| 4 | ECtHR Article 6 port with 4 to 6 redefined fact concepts and existing expert concept labels (Mumford et al. 2023) | LexGLUE; Staliunaite et al. 2024; Medvedeva and McBride 2023 | about 2 weeks | Medium to low in the time window | External validity beyond India | Facts post-decision leakage; concept redefinition effort; space limit of 6 pages |
| 5 | Notify IL-TUR maintainers with a GitHub issue; run `multi_dev` vs test check (needs fresh HF token) | https://github.com/Exploration-Lab/IL-TUR/issues | 1 hour | High | "Data defects unverified / not reported to owners"; completes the audit | None |
| 6 | Add citations and differentiation text for NyayaAnumana (data defect), NyayaReasoner and Santra et al. (abstention), Medvedeva and McBride (forecasting critique) | see Q3 and Q6 | 0.5 day | High | Novelty and related-work objections | None |

**Top 3 by impact x feasibility:** (1) pre-decision facts-only plus FIRAC-APPEALS temporal test; (2) second-annotator concept validation; (3) LLM concept scorer paired against NLI on the validated items. Items 5 and 6 are near-free and should be done regardless.

## Caveats on this research

- Several PDFs were read via local text extraction; tables in the ILDC paper, TathyaNyaya and Nigam and Deroy extracted partly garbled, so numbers quoted from them are limited to the ones I could align with their captions.
- I could not access `multi_dev` (expired HF token) and could not open the NyayaAnumana and TathyaNyaya data hosts.
- The NyayaReasoner entry is a poster abstract page; full results, code and data are not verified.
- The FIRAC-APPEALS ACL Anthology identifier was not retrieved; cite via the Glasgow eprint (Proceedings of the NLLP Workshop 2026, pages 420-431, 28 Oct 2026).
