# Hybrid / selective-prediction experiment for FUZZ-IEEE 2027

Date: 2026-12-01. Scope: which experiment shows the fuzzy layer adds value beyond InLegalBERT, and how to evaluate it. Prior venue/deadline work (`reports/IEEE conference fit and deadlines.md`) is not repeated.

Status tags: [V] = checked against the primary page this session; [S] = seen only in a search snippet or secondary page; [M] = from memory, not re-checked (verify before citing).

## Takeaway

1. **Run a "fuzzy second opinion" hybrid: keep InLegalBERT's prediction, and rank/abstain with a score that combines InLegalBERT's confidence with the FDT's graded support for that prediction.** The FDT then supplies a typed reason (conflict / low evidence / low margin) for each abstention. This is a Hybrid-model / selective-cascade design with precedent (below), it needs no retraining, and it answers "why not just use InLegalBERT?" directly.
2. **A quick label-using preview on the saved test predictions (post-hoc, not for tuning) supports it, but also exposes two traps a reviewer will find.**
   - Rank-sum of InLegalBERT confidence and FDT support in InLegalBERT's direction: AURC 0.2013 -> 0.1826 (paired bootstrap gain +0.018, 95% CI [+0.005, +0.032]); AUGRC 0.1251 -> 0.1142 (gain +0.011 [+0.006, +0.016]). Risk at 50% coverage 0.223 -> 0.194.
   - **Trap 1: the gain is not FDT-specific.** Swapping the FDT for sparse LR gives AURC 0.1852, HistGradBoost 0.1876, TF-IDF+LR 0.1884. Only the crisp CART (4 distinct output values) does nothing (0.1995). So the defensible claim is "a graded concept-based second opinion complements the transformer; crisp does not", not "the FDT is uniquely good". The interpretable typed reason is what only the FDT adds.
   - **Trap 2: part of InLegalBERT's weakness is its bias, not its ranking.** It predicts "accepted" for 28.7% of a 50/50 test set. A Platt fit with intercept (fit in-sample on test here, so leaky and only an indicator) alone gives AURC 0.1845, nearly the full hybrid gain. The paper must therefore include a dev-calibrated (temperature + bias) InLegalBERT baseline, and run the hybrid on top of it.
3. **Temperature scaling cannot change AURC for a binary softmax (verified numerically); an intercept-bearing recalibration can.** Report ECE after temperature scaling for fairness, but do not claim it improves selective ranking.
4. **Metrics to report:** AUGRC (primary multi-threshold), AURC and E-AURC (for continuity with the draft and prior literature), selective risk at fixed coverage (100/90/80/70/50%), ECE before and after temperature scaling, paired bootstrap CIs. Do not rank models of different accuracy on AURC alone.
5. **Conformal/risk-control guarantee is feasible in a few days** as an add-on to experiment #1 (dev has 994 balanced cases), but it is secondary and costs paper space (6-page limit).

## 0. What is already on disk (can experiments run without retraining?)

| Artefact | Where | Present locally? | Notes |
|---|---|---|---|
| Test labels, per-case test probabilities `p1::*` for FDT, InLegalBERT (median seed, 3-epoch registered run), InLegalBERT MC-dropout, sparse LR, CART, RF, HGB, TF-IDF LR, ANFIS, soft fuzzytree | `results/test_predictions.parquet` (committed; 1,517 rows; written by `scripts/09_final_eval.py` L305-311) | Yes | Needs `pyarrow` to read (not installed in the system Python I used; I installed it into the user site). |
| FDT per-case `s_marg`, `s_typed`, `kappa` (conflict), `nu` (evidence), `abst_type`, `abstained@80` | same parquet | Yes | `abst_type` counts: low-margin 1,018, conflict 380, low-evidence 119. |
| InLegalBERT per-seed **dev** and test probabilities (3 seeds; 6-epoch set in `features/inlegalbert_e6/`) | `features/inlegalbert*/seed{s}_{dev,test}.parquet` (written by `src/baselines/inlegalbert.py` L192-199) | **No** (`features/`, `models/`, `data/` are git-ignored and absent in this checkout) | Presumably on Drive/Colab or another machine. |
| FDT dev memberships / concept scores, fitted FDT pickle | `features/`, `models/` | **No** | Needed for any dev-fitted gate or for dev-side crisp-FDT scores. |
| Crisp-FDT per-case test probabilities | computed inside `scripts/13_posthoc.py` (`posthoc_fuzzy_crisp`) | Not saved per case | Re-derivable from `features/` + `models/`. |

**Answer for experiment #1:**
- *Parameter-free version* (rank-sum, or "agree-first then confidence"): runs today from `results/test_predictions.parquet` alone, no retraining and no GPU.
- *Dev-calibrated version* (temperature + bias fit, dev-derived rank CDFs, any threshold chosen for a target coverage/risk): needs the dev InLegalBERT probabilities and dev FDT scores, which exist only if `features/` and `models/` are restored from wherever the Colab outputs were copied. Re-running the FDT stage on dev is cheap (CPU); re-running InLegalBERT is not needed if the seed files can be fetched. Do not tune anything on the test set: the pre-registration/test-lock rules in this repo apply, so any test-side hybrid result must be labelled post-hoc unless its parameters are frozen on dev first.
- Rank-normalising the two scores on test is label-free but transductive; prefer dev-derived empirical CDFs.

## 1. Hybrid designs and precedent

### (a) Gate / deferral from an interpretable model to a black box (or the reverse)
- Wang, "Gaining Free or Low-Cost Transparency with Interpretable Partial Substitute" (Hybrid Rule Sets), ICML 2019: interpretable rules handle the region where the black box is not needed, the black box handles the rest; trained independently of the black box. https://arxiv.org/abs/1802.04346 [V]
- Wang and Lin, "Hybrid Predictive Models: When an Interpretable Model Collaborates with a Black-box Model", JMLR 22(137), 2021 (arXiv 1905.04241 v1 titled "Hybrid Predictive Model"). https://jmlr.org/papers/v22/19-325.html [S]
- Wang, Yang, Li, Wang, "Partially Interpretable Estimators (PIE)", arXiv 2105.02410 (journal version in INFORMS J. Computing). https://arxiv.org/abs/2105.02410 [S] (this is the "Partially interpretable estimators" you named; the authors are Tong Wang et al., not "Wang & Lin").
- Direction matters. These papers keep the *interpretable* model for the easy region. Our setting is the reverse (a black box answers; the interpretable model audits it), so describe it as a "fuzzy auditor" or "second opinion", not as a hybrid in their sense. This is the weaker form of precedent and the draft should say so.

### (b) Learning to defer / reject-option learning
- Madras, Pitassi, Zemel, "Predict Responsibly: Improving Fairness and Accuracy by Learning to Defer", NeurIPS 2018. https://arxiv.org/abs/1711.06664 [V]
- Mozannar and Sontag, "Consistent Estimators for Learning to Defer to an Expert", ICML 2020. https://arxiv.org/abs/2006.01862 [V]
- These train a rejector jointly with the classifier against an expert's decisions; there is no human expert in ILDC, so they are conceptual precedent, not a protocol to copy. A learned rejector over (InLegalBERT confidence, FDT features) trained on dev would be the "learned" variant; with only 994 dev cases and a 16-concept FDT, keep it to a 2-3 parameter combiner.
- Geifman and El-Yaniv, "Selective Classification for Deep Neural Networks", NeurIPS 2017: builds a selective classifier from a trained network and picks the threshold to meet a user-set risk with high probability. https://arxiv.org/abs/1705.08500 [V]
- Domain precedent for legal NLP: Santosh, Chowdhury, Xu, Grabmair, "The Craft of Selective Prediction: Towards Reliable Case Outcome Classification — An Empirical Study on ECtHR Cases", EMNLP Findings 2024. They use coverage, selective risk, AURC, a reversed-pair proportion (RPP) and refinement; confidence estimators are softmax response and MC-dropout variants; no temperature scaling, no fuzzy or rule-based second opinion. https://arxiv.org/abs/2409.18645 , https://aclanthology.org/2024.findings-emnlp.208/ [V] This is the closest published selective-prediction study in legal NLP; cite it and adopt its coverage-risk reporting. The gap it leaves (no interpretable abstention reason, no concept-based audit) is where this paper sits.

### (c) Disagreement between FDT and transformer as an abstention signal
- Conceptual precedent: Jiang, Kim, Guan, Gupta, "To Trust or Not to Trust a Classifier", NeurIPS 2018: trust = agreement between the classifier and a second (nearest-neighbour) model; high agreement gives high precision of correctness. https://arxiv.org/abs/1805.11783 [S]
- Preview on saved test predictions (post-hoc): the two models agree on 64.5% of cases; accuracy of InLegalBERT is 74.7% when they agree (n=978) and 57.3% when they disagree (n=539). Spearman correlation between InLegalBERT confidence and FDT `s_marg` is -0.003, i.e. the two uncertainty signals are essentially independent, which is why combining them can help.
- A binary "disagree -> abstain" gate has coverage fixed at about 64%, so evaluate it as a ranking (agree-first, then InLegalBERT confidence: AURC 0.1983 vs 0.2013 alone; small gain), not a single operating point.

### (d) Fuzzy fusion of transformer confidence and concept memberships
Two ways to realise it:
1. **Fuzzy rule base whose antecedents include the transformer confidence** (linguistic terms Low/Medium/High on InLegalBERT confidence and on FDT support/conflict; rules such as "IF bert-confidence is High AND fdt-conflict is Low THEN answer"). Output is a graded abstain/answer degree. Most "fuzzy-flavoured", directly in this paper's idiom (Ruspini partitions, rule firing strengths), and gives typed reasons for free. Risk: more parameters than 994 dev cases comfortably support; keep terms fixed (3 per input, Ruspini) and rules hand-specified/pre-registered rather than learned.
2. **Fuzzy-integral fusion (Sugeno/Choquet)** of the two classifiers' support for each class. Precedent exists for classifier fusion with fuzzy integrals:
   - Kuncheva, "'Fuzzy' versus 'nonfuzzy' in combining classifiers designed by Boosting", IEEE Trans. Fuzzy Syst. 11(6):729-741, 2003: fuzzy integral and decision templates compared with non-fuzzy combiners on six datasets (reports fuzzy combiners consistently better). [S] (details from a search snippet; open the IEEE page before citing numbers.)
   - Tahani and Keller (1990) fuzzy-integral fusion in computer vision; lambda-fuzzy measure. [S, secondary only; original not seen]
   - Islam, Anderson et al., "Enabling Explainable Fusion in Deep Learning with Fuzzy Integral Neural Networks" (Choquet integral as a network layer to fuse heterogeneous deep nets). https://arxiv.org/abs/1905.04394 [S]
   - FUZZ-IEEE 2022: "Analysis of Sub-Integral Functions in the Aggregation of Classification Results Using Generalizations of the Choquet Integral on the Example of Emotion Classification" (DOI 10.1109/FUZZ-IEEE55066.2022.9882597). [S, metadata only]
   - Ghadiri et al., Choquet-integral fusion of pretrained BERT-based models plus a fuzzy rule-based fusion module for health text. Venue not confirmed. [S]
   - Wang, Pedrycz, Ishibuchi, Zhu (IEEE TFS, 2025) fusion of explainable deep-learning features with Sugeno/Choquet integrals. [S]
   - With two sources, a Choquet integral reduces to a weighted/ordered average with an interaction term, so it is a small step beyond the rank-sum score; implement it only if a reviewer-facing "fuzzy" label is wanted. Do not describe a 2-input Choquet as a major contribution.
- Fuzzy reject-option precedent at FUZZ-IEEE (for the abstention half of the story):
  - Hühn and Hüllermeier, "FR3: A Fuzzy Rule Learner for Inducing Reliable Classifiers", IEEE Trans. Fuzzy Syst. 17(1):138-149, 2009: fuzzy rules distinguish conflict and ignorance, used to abstain. https://dblp.uni-trier.de/rec/journals/tfs/HuhnH09.html [S] This is the natural precedent for the conflict / low-evidence typing; cite it.
  - Nojima and Ishibuchi, FUZZ-IEEE 2016, "Multiobjective fuzzy genetics-based machine learning with a reject option" [S, dblp], and Nojima et al., FUZZ-IEEE 2023, "Fuzzy Classifiers with a Two-Stage Reject Option" (first stage threshold on fuzzy confidence, second stage an ML model; DOI 10.1109/FUZZ52849.2023.10309729) [S, abstract-level only].
  - **Novelty threat:** Fumanal-Idocin and Andreu-Perez, "Evidential Rule Learning for Interpretable Classification with Abstention" (FERL), arXiv 2608.05859, 6 Aug 2026: fuzzy rule models whose belief/plausibility/abstention come directly from fuzzy memberships. https://arxiv.org/abs/2608.05859 [V, abstract only]. It is tabular and rule-learner-focused, not a transformer hybrid or legal, but reviewers may know it; cite and position against it.
  - Negative result to be aware of: a 2026 single-author preprint reports that naive Dempster-Shafer/Bayesian-odds fusion of an LLM with other uncertainty signals can double calibration error on ECtHR (0.16 -> 0.46), while a conformal wrapper gives operational value. https://arxiv.org/abs/2608.14617 [V abstract; single-author, low-trust, do not lean on it]. Lesson: fuse ranks/scores, then recalibrate on dev; do not stack probability-like quantities naively.
- I found **no** FUZZ-IEEE paper that combines a fine-tuned transformer, a fuzzy rule base and abstention in legal text [searches only; cannot rule out]. A "first" claim should be worded cautiously ("to our knowledge").

## 2. Evaluation of selective classification

- **AURC critique.** Traub et al., "Overcoming Common Flaws in the Evaluation of Selective Classification Systems", NeurIPS 2024 (spotlight): AURC is built on selective risk, which ignores rejected cases and so over-weights high-confidence failures; it can reverse the ranking of two systems relative to classification performance plus ranking quality. They define five requirements for multi-threshold metrics (task alignment, monotonicity, ranking interpretability, confidence-score flexibility, error flexibility); AURC and E-AURC violate monotonicity/interpretability; failure-AUROC ignores classifier accuracy. They propose AUGRC, the area under the generalized risk-coverage curve (risk = joint probability of accepting and erring), bounded in [0, 1/2], decomposing as (1 - AUROC_f) * acc * (1 - acc) + 0.5 * (1 - acc)^2, and report that it changes rankings on 5 of 6 datasets with 13 scores. Selective risk at a given coverage is endorsed for communicating a working point, not for benchmarking. They suggest a partial AUGRC if only part of the coverage range matters. Code: github.com/IML-DKFZ/fd-shifts. https://arxiv.org/abs/2407.01032 (HTML v2 read), https://proceedings.neurips.cc/paper_files/paper/2024/hash/047c84ec50bd8ea29349b996fc64af4b-Abstract.html [V for arXiv content; NeurIPS venue from search result]
- **AURC as a standard.** Jaeger et al., ICLR 2023 (oral), advocate AURC for failure detection. https://arxiv.org/abs/2211.15259 [S]. Geifman et al. introduced E-AURC (AURC minus the optimal AURC for the same accuracy) [M: "Bias-Reduced Uncertainty Estimation for Deep Neural Classifiers", ICLR 2019; not re-checked].
- **Fairness of comparing AURC across models with different accuracy.** Not fair as a statement about *ranking quality*: AURC contains the model's own error rate, so InLegalBERT (68.6% accurate) has a head start over the FDT (63.3%). E-AURC subtracts the optimal curve but still depends on accuracy (Traub et al.). Cattelan and Silva (UAI 2024) report that after post-hoc optimisation the selective performance of a classifier is "almost entirely determined by its accuracy" on ImageNet classifiers. https://arxiv.org/abs/2305.15508 [V abstract]. Implication for this paper: (i) compare the FDT with InLegalBERT using AUGRC *and* a ranking-only metric (failure-AUROC, i.e. AUROC of confidence for detecting each model's own errors); (ii) the clean like-for-like claim is the *hybrid versus InLegalBERT with the same predictions* (same accuracy by construction, so any metric difference is pure ranking), which sidesteps the accuracy confound entirely. That is a methodological strength of experiment #1.
- **Repo numbers (this checkout, from the saved test parquet; matches `results/selective.csv`):** InLegalBERT AURC 0.2013, E-AURC 0.1456, AUGRC 0.1251; FDT (`s_marg`) AURC 0.2830, E-AURC 0.2055, AUGRC 0.1587. InLegalBERT MC-dropout mean is slightly worse (AURC 0.2066), consistent with Santosh et al. only partly (they found MC-dropout reliable on ECtHR).

**Recommended metric set for the paper (main table + one curve):**

| Metric | Role | Why |
|---|---|---|
| AUGRC (lower better) | Primary multi-threshold | Addresses Traub et al.; monotone in accuracy and ranking |
| AURC and E-AURC | Secondary, continuity | Draft already reports them; the field still uses them |
| Failure-AUROC of the confidence score | Ranking-only | Separates ranking quality from accuracy |
| Selective risk at 100/90/80/70/50% coverage (with CI) | Operating points | Readable by non-specialists; already in `results/selective.csv` |
| ECE before/after temperature scaling | Calibration | Needed for the calibration narrative; see section 3 |
| Paired bootstrap CIs (and Holm for the pre-registered contrasts) | Inference | Same `paired_bootstrap` helper as `scripts/13_posthoc.py`; resample cases, recompute the full curve each time |
| Ties: report number of distinct confidence values | Diagnostic | The crisp tree's 9 values vs 1,515 for the FDT already carry the story; CART gives 4 values here |

State explicitly that AURC differences between models of different accuracy are not read as ranking-quality differences.

## 3. Calibration and temperature scaling

- Guo, Pleiss, Sun, Weinberger, "On Calibration of Modern Neural Networks", ICML 2017: temperature scaling is a single-parameter Platt variant that divides logits by T and works well on most datasets. https://arxiv.org/abs/1706.04599 [V]
- **Does it change AURC? No for a binary softmax with one temperature.** With logit difference z, the max-probability is sigmoid(|z|/T), monotone in |z|; predictions (sign of z) and the confidence ranking are unchanged for any T > 0, so AURC/AUGRC/E-AURC are unchanged up to ties. Cattelan and Silva make the matching statement for max-logit and logits-margin ("TS does not affect the ranking") [V from search snippet, not full text]. Multi-class softmax max-probability can change ranking under T; that does not apply to the binary ILDC task.
- **Verified numerically** on `results/test_predictions.parquet` (median-seed InLegalBERT): AURC 0.2013 at T=2 and T=5, 0.2014 at T=0.5 (the 0.0001 difference is float saturation/ties near probability 1); accuracy unchanged at 0.6856.
- **Not invariant: any recalibration with an intercept** (Platt with bias, vector/matrix scaling, per-class thresholds) because the confidence becomes |a z + b|. An in-sample Platt fit on test gave a=0.34, b=0.49, accuracy 0.683, AURC 0.1845 (leaky; illustrates the mechanism, not a result). Reason: InLegalBERT is biased toward "rejected" (prediction accepted-rate 28.7% on a 50% accepted test set; precision of "accepted" predictions 0.83, of "rejected" 0.63).
- Protocol: fit T (NLL on dev) for the ECE comparison; fit (a, b) on dev for a second "bias-corrected InLegalBERT" baseline; report both. Temperature scaling will lower ECE but cannot repair the accepted-rate bias; say so. The existing statement that InLegalBERT is "badly calibrated" (ECE 0.214) needs the post-temperature number next to it, otherwise a reviewer will apply T themselves.
- Galil et al. (ICLR 2023, 523 ImageNet classifiers) report that temperature scaling generally improved AUROC/selective prediction for multi-class models, which is a multi-class effect and does not carry over to the binary case. https://arxiv.org/abs/2302.11874 [S; abstract page does not show the TS finding, which comes from the search summary of the full text]

## 4. Conformal / risk control with FDT-based scores

- Selective classification with a probabilistic guarantee on the risk of the accepted set: Geifman and El-Yaniv 2017 (SGR). https://arxiv.org/abs/1705.08500 [V]
- Learn then Test (Angelopoulos, Bates, Candès, Jordan, Lei): risk control as multiple hypothesis testing over a threshold grid; any model, no refitting. https://arxiv.org/abs/2110.01052 [V]
- Conformal Risk Control (Angelopoulos, Bates, Fisch, Lei, Schuster): control the expectation of a monotone loss. https://arxiv.org/abs/2208.02814 [V] Its guarantee is on an *expected* loss; for "error rate among accepted cases" (a ratio) use LTT/SGR-style high-probability bounds, or conformal risk control with a loss defined on a fixed-coverage rule. Do not mix these up in the text.
- Gentle introduction: Angelopoulos and Bates, arXiv 2107.07511 [M]. Risk-controlling prediction sets (Bates et al., JACM 2021, arXiv 2101.02703) [M].
- Legal-NLP angle: no conformal/risk-control paper on legal outcome prediction found (search only). Selective prediction on ECtHR exists (Santosh et al., above).
- **Feasibility here.** Dev has 994 cases (50/50), the test set 1,517; a threshold on a hybrid score is a one-parameter family, so an LTT/SGR bound is about 30-60 lines (binomial upper confidence bound on dev error among accepted, select the lowest threshold that keeps the bound under alpha, report realised test risk and coverage). Rough guide from the post-hoc preview: at about 70% coverage test risk was 0.235, so a target alpha around 0.28 at delta 0.1 might be feasible on 994 dev cases; this is an estimate, not a result. Caveats: dev-to-test exchangeability (near-duplicates between train and test are known; use the dedup test subset as a robustness check); the guarantee is marginal, not conditional on typed-abstention groups; the nonconformity score is not "FDT memberships alone" but the hybrid score, since the FDT alone is the weaker ranker. Effort: 1-2 days given dev scores are available. Paper cost: one small table or a half-column figure.

## 5. Interpretable abstention: does explaining why a model abstains help?

Direct evidence is thin. What I could verify:
- Bansal et al., CHI 2021: AI explanations increased acceptance of AI advice regardless of correctness and did not improve complementary team performance beyond showing confidence. https://arxiv.org/abs/2006.14779 [S via search summary]. Caution for any "explanations help" claim.
- Jabbour et al., arXiv 2508.07617 (259 clinicians): selective prediction (AI abstains) recovered accuracy under inaccurate AI (56% -> 64% vs 66% without AI) but clinicians told the AI abstained missed 18% more diagnoses and 35% more treatments. https://arxiv.org/abs/2508.07617 [V abstract]. The abstract does not describe testing reasons for abstention.
- Wolczynski et al., arXiv 2610.27258 (Oct 2026), preregistered study: abstention increased advice acceptance for high-perceived-expertise users and tended to decrease it for low-expertise users. https://arxiv.org/abs/2610.27258 [V abstract]. Reasons for abstention not described in the abstract.
- Lenders et al., ECML PKDD 2024 (IFAC): rule-based, interpretable rejection with a transparent trail for human review of rejected cases; no human study in the abstract. https://arxiv.org/abs/2503.18826 [V]
- Dvijotham et al., Nature Medicine 2023 (CoDoC): learned deferral to clinicians with 25% fewer false positives (UK screening data); the deferral is not explained. https://doi.org/10.1038/s41591-023-02437-x [S]
- I found **no** study isolating the effect of an explained abstention reason (conflict vs low evidence) on users, in legal or medical AI. Treat "interpretable abstention helps users" as a hypothesis for future work; the paper can only claim that the *reason is available and auditable*, and can quantify whether the types carry information (e.g., InLegalBERT accuracy by FDT abstention type, preview below) without any human-study claim.
- Preview of that cheap analysis (post-hoc, saved parquet): InLegalBERT accuracy within FDT abstention types is low-margin 0.702 (n=1,018), conflict 0.655 (n=380), low-evidence 0.639 (n=119); FDT accuracy is 0.679 / 0.532 / 0.571. So FDT "conflict" cases are hard for the FDT itself (53%) but only moderately harder for InLegalBERT (66%); the types are informative about the FDT, less about the transformer. Report this honestly; it argues that the typed reasons explain the FDT's own abstentions better than they explain InLegalBERT's errors.

## 6. Concrete protocol for experiment #1: "Fuzzy second opinion on InLegalBERT"

**Claim to test (pre-state it):** H-hyb: for the same InLegalBERT predictions, a score combining InLegalBERT confidence with the FDT's graded support yields a lower AUGRC than InLegalBERT confidence alone, and than the dev-calibrated InLegalBERT; and the gain is smaller or absent when the FDT is replaced by its crisp version. Do not pre-state "FDT beats sparse LR as second opinion"; the preview shows it will not.

**Inputs (per case):** y; InLegalBERT p1 (logit z_B); FDT p1 / membership mu, `s_marg`, `kappa`, `nu`, `abst_type`. (Test: in `results/test_predictions.parquet`. Dev: restore from `features/`, `models/`.)

**Step 0 (dev only; no test labels).**
1. Fit temperature T_B on dev NLL for InLegalBERT; fit (a, b) Platt with intercept on dev for the bias-corrected variant "BERT-cal". Freeze.
2. Define the FDT support for a given predicted class c: s_F(c) = mu_c - mu_{1-c} (signed margin in the direction of the transformer's prediction), plus the typed components kappa and nu.
3. Compute dev empirical CDFs F_B (of |z_B|/T_B) and F_F (of s_F) so scores can be rank-normalised without test statistics.

**Step 1: candidate scores (all keep the InLegalBERT, or BERT-cal, prediction; therefore identical accuracy):**
- S0: InLegalBERT max-prob (baseline A). S0': BERT-cal max-prob (baseline B, the fair one).
- S1: agree-first, then InLegalBERT confidence.
- S2: F_B(conf_B) + F_F(s_F) (main; pre-specified equal weights, no tuning).
- S3: fuzzy rule base on (conf_B, s_F, kappa): fixed Ruspini partitions with 3 terms each, rule consequents hand-specified (e.g. High/High -> answer, conflicting -> defer); output = firing strength of "answer". Optional, only if time allows; it is the explicitly "fuzzy" variant and gives typed reasons.
- Controls for "is it the fuzziness / the FDT?": S2 with the second model replaced by (i) crisp FDT (same tree, crisp terms; 9 distinct values), (ii) CART, (iii) sparse LR on concepts, (iv) HGB on concepts, (v) TF-IDF LR (text, no concepts). Expect (iii)-(v) to match S2; (i)-(ii) to not.
- Optional prediction-level hybrid S4: use the FDT's prediction when its dev-derived confidence is above a dev-chosen cut, else InLegalBERT's. In the preview, switching when FDT confidence is in its top 30% gave accuracy 0.709 vs 0.686 (post-hoc; the cut was not chosen on dev), so this is worth a dev-side look. It changes accuracy, so evaluate it separately from the ranking-only scores.

**Step 2: single locked test evaluation (reuse the test-lock/log convention).** For every score: AUGRC, AURC, E-AURC, failure-AUROC, selective risk and coverage at {100, 90, 80, 70, 50}%, 95% paired-bootstrap CIs (resample cases, B as in `scripts/13_posthoc.py`), ECE with T_B applied. Primary contrast: S2 vs S0' on AUGRC. Secondary: S2 vs S0, S2 vs crisp-FDT control, S2 vs sparse-LR control (report as a tie if CIs overlap). Holm over the primary and the two secondary contrasts. Repeat on the 3 InLegalBERT seeds (and on the 6-epoch set) to show the gain is not a seed artefact; repeat on the dedup test subset.

**Step 3: typed-reason table.** Within the S2 abstained set at 80% coverage, tabulate FDT abstention type (conflict / low evidence / low margin; 88% were conflicts in the draft's FDT-alone setting, so recompute for the hybrid), InLegalBERT accuracy in each, and agreement rate with the FDT. Qualitatively list 2-3 conflict cases from `results/qualitative_examples.md` with the rule trace.

**Step 4 (optional, 1-2 days): risk-controlled version.** On dev, choose the smallest-coverage-loss threshold of S2 whose binomial/LTT upper bound on accepted-set error is below alpha at delta = 0.1; report realised test risk and coverage once; compare with the same procedure on S0'.

**Compute/effort:** parameter-free S1/S2 on the saved parquet: under an hour of code, seconds to run. Dev-calibrated version: half a day once `features/` and `models/` are restored (CPU only). S3: another half day. Step 4: 1-2 days. No GPU and no InLegalBERT retraining in any step if the seed files are recoverable.

**Preview already obtained (post-hoc, test labels, no dev fitting, for planning only):**

| Score (prediction = InLegalBERT, acc 0.686) | AURC | AUGRC |
|---|---|---|
| InLegalBERT max-prob | 0.2013 | 0.1251 |
| MC-dropout mean max-prob | 0.2066 | 0.1293 |
| Agree-first, then InLegalBERT conf | 0.1983 | 0.1217 |
| Rank-sum with FDT support (S2-like) | 0.1826 | 0.1142 |
| Rank-sum with sparse LR support | 0.1852 | 0.1148 |
| Rank-sum with HGB support | 0.1876 | 0.1157 |
| Rank-sum with TF-IDF+LR support | 0.1884 | 0.1148 |
| Rank-sum with soft fuzzytree support | 0.1948 | 0.1175 |
| Rank-sum with CART support (4 values) | 0.1995 | 0.1191 |
| Rank-average of the two *confidences* (ignores direction) | 0.2359 | 0.1353 |
| Platt(a,b) fitted on test (leaky) | 0.1845 | 0.1202 |
| Platt(a,b) on test + FDT support (leaky) | 0.1734 | 0.1113 |

Selective risk, InLegalBERT vs S2-like, at coverage 90/80/70/50%: 0.294 / 0.278 / 0.266 / 0.223 vs 0.286 / 0.261 / 0.235 / 0.194. Note that the FDT's *own* confidence ignoring direction (rank-average of confidences) hurts, so the direction (support for the transformer's predicted class) is essential. Scripts: scratchpad only (not in the repo).

## 7. Ranked experiments

| Rank | Experiment | Primary refs | Protocol in this repo's terms | Effort / reuses saved predictions? | Reviewer objection defused | Main risk |
|---|---|---|---|---|---|---|
| 1 | **Fuzzy second opinion on InLegalBERT** (S1-S3 vs dev-calibrated InLegalBERT, with crisp/sparse-LR/HGB controls, AUGRC primary, typed-reason table) | Wang 2019 (HyRS), Wang and Lin 2021, Jiang 2018, Hühn and Hüllermeier 2009, Traub 2024, Santosh 2024 | Section 6 | Parameter-free: <1 h on `results/test_predictions.parquet`. Dev-calibrated: 0.5 day + restore `features/`, `models/`. No retraining | "Why not just use InLegalBERT?" (same predictions, better abstention, plus typed reasons); "fuzziness only beats its own crisp version" (crisp control shows the graded memberships are what lets the second opinion rank); "InLegalBERT is badly calibrated" (answered with the T and bias-corrected baselines) | Gain may be reproduced by bias correction or by sparse LR; must be reported honestly as "complementary signal, interpretability is the FDT's added value" |
| 2 | **Metric and calibration hardening of the existing comparison** (AUGRC + AURC + E-AURC + failure-AUROC + risk@coverage with CIs; temperature-scaled and bias-corrected InLegalBERT; show T-invariance of AURC) | Traub 2024, Guo 2017, Jaeger 2023, Cattelan and Silva 2024, Santosh 2024 | Sections 2-3 | Hours; needs dev for T and (a, b) | "AURC is unfair across accuracies"; "you did not temperature-scale the baseline" | Under AUGRC the FDT-vs-BERT gap may narrow or widen; report either way. Cheap and should be done regardless of #1 |
| 3 | **Risk-controlled abstention at a chosen coverage** (SGR/LTT bound on dev, realised on test, using the hybrid score) | Geifman and El-Yaniv 2017, Angelopoulos et al. (LTT 2021; CRC 2022) | Section 6 step 4 | 1-2 days after #1 | "No guarantee / just a heuristic score"; gives a deployable statement in legal-risk terms | Guarantee is marginal and rests on dev-test exchangeability; 6-page budget; the "FDT memberships as nonconformity" framing is weaker than the hybrid score |

Not recommended for this submission: a learned deferral network (Madras/Mozannar style; no expert decisions, too few dev cases), a full Choquet-integral fusion as a headline contribution (two inputs; low added value), and a human study (no precedent found for explained abstention reasons, and the time left is about six weeks).

## 8. Items to verify before citing

- Traub et al. as NeurIPS 2024 spotlight (NeurIPS proceedings page appeared in search; arXiv abstract page lists no venue).
- Wang and Lin JMLR page details; PIE authorship (Wang, Yang, Li, Wang).
- Kuncheva 2003 results; Tahani and Keller 1990; Wang et al. TFS 2025; Ghadiri et al. venue; FUZZ-IEEE 2022 Choquet paper; Nojima et al. FUZZ-IEEE 2023 and 2016 contents.
- Geifman et al. 2019 for E-AURC; Angelopoulos and Bates 2107.07511; Bates et al. 2101.02703 (memory only).
- Galil et al. temperature-scaling statement; Bansal et al. summary wording (taken from search summaries).
- FERL (2608.05859) and the 2608.14617 preprint: dates and IDs as returned by arXiv this session, abstracts only; check whether they are peer reviewed.
- All numerical previews in sections 0-6 are post-hoc on the test set using the median-seed 3-epoch InLegalBERT probabilities in the parquet; they select nothing and must be recomputed under the dev-frozen protocol before any number enters the paper.
