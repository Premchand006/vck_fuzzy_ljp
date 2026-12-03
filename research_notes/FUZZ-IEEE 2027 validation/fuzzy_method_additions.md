# Fuzzy-methodology additions that would raise FUZZ-IEEE 2027 novelty (6-week, laptop/Colab budget)

Researched 2026-12-01. Primary sources only (arXiv, publisher/proceedings pages). Project facts come from `reports/IEEE conference fit and deadlines.md`, `research_notes/IEEE conference fit and deadlines/project_assessment.md`, and the repo (`src/abstain/scores.py`, `src/concepts/score_tier1.py`, `results/*.csv`). Items I could not confirm from a primary page are marked **[UNVERIFIED]**. Effort figures are my own estimates, not sourced.

## Takeaway

1. **Do the interval-valued / non-singleton input-uncertainty extension first.** It is the only candidate that is both a core FUZZ-IEEE topic (type-2 / interval-valued fuzzy sets) and a genuine way out of Prop. 2, because the abstention score depends on a per-case input-uncertainty width and not only on the class-membership margin. The per-sentence NLI scores it needs were already stored by the scoring script (`pairs` parquet, one row per doc, concept and retrieved sentence, with the signed support `a`). Prior art exists for interval-valued fuzzy trees and rules on tabular data (Sanz et al. 2012, 2013) and for IT2 + conformal on small UCI/KEEL data (Fumanal-Idocin & Andreu-Perez 2025). I found no application to text or legal data (search-based; not exhaustive).
2. **Add conformal / risk-controlled selective prediction second (tie on score).** It is the cheapest way to add a guarantee, and it lets the paper restate the one good result (fuzzy vs crisp AURC) as a guaranteed operating-point gap. Its novelty is bounded because Fumanal-Idocin & Andreu-Perez (2025) already combine conformal prediction with fuzzy rule-based classifiers, and the Ex-Fuzzy library ships a `ConformalFuzzyClassifier`.
3. **Add a proper interpretability table third.** This is cheap and expected by the fuzzy community, but it raises depth rather than novelty. With only 2 concepts in the rule base, the metrics will look flattering and may be called trivial, so pair them with a rule-stability measure.
4. **Do not expect "epistemic vs aleatoric" reject based on leaf support or rule conflict to help.** The repo already implements both quantities (`n_eff`/`evidence` = leaf support, `conflict` = rule disagreement) and they were null. A different, non-margin signal is needed (candidate 1, or a concept-space distance reject).
5. **Learned membership functions and CBM positioning are low-novelty fixes.** Treat them as a sensitivity analysis and a related-work paragraph.

A structural point worth stating in the paper (my inference from Prop. 1, not found in the literature): under a strong partition, total rule activation is identically 1 at every input. The "no rule fires, so reject" mechanism that classic rule-based systems use for distance/ignorance reject is therefore unavailable in this FDT by construction. Ignorance must come from a second-order source (input-space density or distance, or input-uncertainty width).

---

## Candidate 1. Ambiguity vs ignorance reject, and where a non-margin signal can come from

**What it is.** Chow's ambiguity reject rejects near the decision boundary. Dubuisson & Masson (1993) added a distance reject for inputs far from all known classes. Both are defined in the original paper, parametrically and non-parametrically ([Pattern Recognition 26:155-165, DOI 10.1016/0031-3203(93)90097-G](https://www.bohrium.com/paper-details/a-statistical-decision-rule-with-incomplete-knowledge-about-classes/812396799246467073-2432), abstract only). The Hendrickx et al. survey formalises the same split as ambiguity vs novelty rejection ([Machine Learning 113:3073-3110, 2024; arXiv 2107.11277](https://arxiv.org/abs/2107.11277)).

**Key references.**
- Fuzzy classifiers with reject: Nojima & Ishibuchi, FUZZ-IEEE 2016, "Multiobjective fuzzy genetics-based machine learning with a reject option" (pp. 1405-1412; [dblp](https://dblp1.uni-trier.de/rec/conf/fuzzIEEE/NojimaI16.html)); "Fuzzy Classifiers with a Two-Stage Reject Option", FUZZ-IEEE 2023, DOI [10.1109/FUZZ52849.2023.10309729](https://api.crossref.org/works/10.1109%2FFUZZ52849.2023.10309729). I read only a related Japanese-symposium abstract ([Kawano et al.](https://www.jstage.jst.go.jp/article/fss/38/0/38_250/_article/-char/en)): after the threshold decision, low-confidence patterns go to a k-NN classifier, and if k-NN and the fuzzy classifier agree the label is output. This is built to avoid over-rejection, and the abstract does not name ambiguity vs distance as such. I could not read the 2023 paper itself. A 1998 Ishibuchi & Nii paper on fuzzy classification with reject options is attributed in a search summary, but I could not open it **[UNVERIFIED]**.
- Aleatoric vs epistemic: Hüllermeier & Waegeman, *Machine Learning* 110:457-506 (2021), DOI 10.1007/s10994-021-05946-3 ([arXiv 1910.09457](https://arxiv.org/abs/1910.09457)). Senge et al., *Information Sciences* 255:16-29 (2014), "Reliable classification: Learning classifiers that distinguish aleatoric and epistemic uncertainty" ([record](https://epub.ub.uni-muenchen.de/91515/); the full text was not available to me). The Hüllermeier & Waegeman survey credits Senge et al. with being the first to motivate the distinction in ML (per a search summary; not checked in the paper).
- The tree/forest instantiation of Senge's measure is in Shaker & Hüllermeier, "Aleatoric and Epistemic Uncertainty with Random Forests", IDA 2020, LNCS 12080:444-456 ([arXiv 2001.00893](https://arxiv.org/abs/2001.00893); formulas below from the [HTML version](https://arxiv.org/html/2001.00893v1)). For a leaf with p/n class counts and relative likelihood π_H(θ): π(+) = sup_θ min(π_H(θ), 2θ−1), π(−) = sup_θ min(π_H(θ), 1−2θ), epistemic u_e = min(π(+), π(−)), aleatoric u_a = 1 − max(π(+), π(−)). The extracted text had the likelihood exponents swapped, so check against the PDF. Their experiments (UCI spect and diabetes, 50 trees) found no systematic performance difference between aleatoric-based and epistemic-based rejection.
- Caveat on the entropy-based decomposition (total = aleatoric + epistemic): Wimmer et al., UAI 2023, [PMLR 216:2282-2292](https://proceedings.mlr.press/v216/wimmer23a.html), argue it has incoherencies. Avoid selling the additive split.
- Belief-function route: Shiraishi, Ishibuchi & Nakata ([arXiv 2506.03588](https://arxiv.org/html/2506.03588v1)) put an explicit "I don't know" mass into a learning fuzzy-classifier system (Fuzzy-UCS) and use Dempster-Shafer combination. The paper reports gains in macro-F1 on 30 UCI/Kaggle datasets. It reports no reject threshold. Denoeux-style evidential classifiers frame rejection as set-valued prediction ([Ma & Denoeux, Knowledge-Based Systems 2021, via search summary](https://scispace.com/pdf/partial-classification-in-the-belief-function-framework-2m1j46e0mo.pdf)).

**Done for text/legal?** I found nothing on a fuzzy-rule reject with ambiguity/ignorance typing for legal text (search-based). The ECtHR selective-prediction work already cited by the project is neural, not fuzzy.

**Can the FDT escape Prop. 2?** Formally yes: any score that uses a second statistic besides the margin is not a function of the one-dimensional margin. In practice, only some sources would add information.
- *Leaf support / Dirichlet / Senge-style epistemic from leaf counts.* This is already tried. `evidence()` = `n_eff / (n_eff + lam)` with `n_eff = F @ leaf_N` is the leaf-support signal, and dev tuning picked exponent b = 0. The leaves also hold hundreds of training cases each (7 leaves, about 5,000 documents), so u_e from counts is nearly constant and u_a collapses to a monotone function of the margin. This is my reasoning from the formulas above, not a measurement. Expect no gain.
- *Rule conflict.* Also already tried (`conflict()` κ, exponent a = 0). In a BALD/mutual-information reading, between-rule disagreement is exactly the "epistemic" term of an ensemble decomposition, so a Senge/Shaker leaf-mixture version would largely repeat κ.
- *What would be new:* (a) per-case input uncertainty from candidate 2 below; (b) a concept-space distance or density reject in the Dubuisson-Masson / Nojima 2023 style (k-NN or Mahalanobis in the 16-d concept space), used as a second stage and evaluated as a 2-D (margin, distance) reject region; (c) bootstrap-bagged FDTs (each fits in seconds) giving interval-valued class memberships by disagreement across trees. Option (c) cites Shaker & Hüllermeier directly, but a bagged ensemble weakens the "7 readable rules" selling point.

**Pipeline fit.** `src/abstain/scores.py` already has the typed-score slot. A distance reject needs only the 16-d `z` matrix and train statistics.

**Effort.** Option (b) takes 2-3 days. Option (c) takes 3-4 days.

**Weakness fixed.** Typed abstention is null by construction; Prop. 2 is elementary. Only partly: a distance reject has Nojima 2023 as a close precedent, so the novelty gain is moderate. Empirical gain is uncertain because the pre-registered ν (support) signal was already null.

---

## Candidate 2. Interval-valued / interval type-2 treatment of the concept scores (FOU from top-m NLI spread)

**What it is.** Each concept score z_k comes from the signed NLI support of the top-m (m = 5) retrieved sentences, aggregated by max. The spread of the 5 values is a per-case, per-concept uncertainty. Two standard fuzzy formalisms use such uncertainty:
- *Non-singleton fuzzification* (input is a fuzzy set or interval, not a point): Mouzouris & Mendel, "Nonsingleton fuzzy logic systems: theory and application", IEEE Trans. Fuzzy Syst. 5(1):56-71, 1997, DOI [10.1109/91.554447](https://www.bohrium.com/paper-details/nonsingleton-fuzzy-logic-systems-theory-and-application/812459649042219011-2423) (details from a bibliographic aggregator; author list/pages **[UNVERIFIED]**). This is the formally correct name for "uncertain input, ordinary type-1 terms".
- *Interval type-2 / interval-valued membership functions*, where uncertainty sits in the term itself and the footprint of uncertainty (FOU) fully describes an IT2 set. Mendel & Wu's *Perceptual Computing* (Wiley/IEEE Press, 2010) builds IT2 sets from interval data and uses footprints for decisions ([book listing](https://www.reliable-computing.org/mendel10.pdf)). Mendel's rule-based IT2 textbook is *Uncertain Rule-Based Fuzzy Logic Systems* (2001; a 2017 second edition exists but I could not confirm it **[UNVERIFIED]**).

Applying uncertain inputs to a tree gives each leaf an interval firing strength, so class memberships become intervals [lo_c, hi_c]. Interval-dominance abstention (abstain when neither class interval dominates) is the fuzzy analogue of credal-set maximality (my analogy).

**Key references on fuzzy trees/rules with interval values.**
- Sanz, Bustince, Fernández & Herrera, "IIVFDT: Ignorance Functions based Interval-Valued Fuzzy Decision Tree with Genetic Tuning", IJUFKS 20(Suppl. 2):1-30, 2012 ([record](https://digibug.ugr.es/handle/10481/65892); [PDF](https://sci2s.ugr.es/sites/default/files/ficherosPublicaciones/1522_S0218488512400132.pdf)). A fuzzy-ID3 tree whose labels are interval-valued fuzzy sets; interval length encodes an ignorance degree; genetic tuning picks the ignorance degree per set.
- Sanz, Fernández, Bustince & Herrera, "IVTURS", IEEE Trans. Fuzzy Syst. 21(3):399-411, 2013, DOI 10.1109/TFUZZ.2013.2243153 ([record](https://digibug.ugr.es/handle/10481/64936)). Interval-valued reasoning with tuning and rule selection; reported to beat FARC-HD and FURIA.
- Fumanal-Idocin & Andreu-Perez, "Reliable Classification with Conformal Learning and Interval-Type 2 Fuzzy Sets" ([arXiv 2504.15360](https://arxiv.org/abs/2504.15360), April 2025, preprint; no venue stated). Three quantile-based terms, with the lower membership function capped at 0.8 to build the FOU (a fixed shape, not data-driven spread); conformal sets; 8 small KEEL datasets; accuracy mixed vs type-1; IT2 needs more tuning and has higher variance. The authors list general type-2 and additional uncertainty metrics as future work and give no dedicated epistemic-uncertainty experiment.
- Text-adjacent IT2 work I found is sparse: an interval type-2 emotion-word study for Igbo ([DOAJ record](https://doaj.org/article/4685cd807088499d97b35aa28def31b1)) and an interval-valued sentiment rule learner at FUZZ-IEEE 2023 (FuzzySentClass, found via search snippet only; not opened **[UNVERIFIED]**). I found no IT2/interval-valued fuzzy tree or rule model on legal text.

**Done for text/legal?** No hit in my searches (not exhaustive). The tabular precedents above mean the reviewer-visible novelty is "FOU from per-case retrieval-NLI spread, propagated through a Ruspini tree, with an abstention rule that is not a function of the margin".

**Pipeline fit (checked in the repo).**
- `src/concepts/score_tier1.py` stores one row per (doc, concept, retrieved sentence) with the signed support `a`, retrieval rank and similarity. Its docstring says concept vectors for other aggregators are "derived later without re-running models". With `m_max = 5`, each concept has up to 5 values per document, so a per-case lower/upper score or spread needs no new NLI run. **Caveat: the pairs parquet is not in the repo listing. Confirm it exists on the machine or Drive. If not, re-running NLI is the cost driver (rough size: docs × 16 concepts × 5 sentences; a Colab GPU job, runtime not estimated).**
- Interval fuzzification: let `[z_lo, z_hi]` be, for example, the min and max (or a quantile range) of the stored top-m `a` values mapped to [0,1]. For each Ruspini term, the membership interval is the min and max of the triangular function over `[z_lo, z_hi]` (a few lines of NumPy). Push intervals through the tree by interval product; because every rule sees the same underlying input, sum-to-1 still ties the class intervals together (sketch, unproven).
- Abstention rule: abstain if no class interval dominates. Sketch of a possible "Prop. 3" (my derivation, unproven): in the binary case, interval-dominance abstention equals "the margin changes sign somewhere inside the per-case input box", which depends on local sensitivity and the box width, not on the margin value alone. It reduces to the margin rule when the width goes to 0. That is a formal statement that is not the elementary Prop. 2.
- Evaluation: (i) AURC vs margin baseline; (ii) a partial-effect test (regress error on margin and width) so a null AURC still yields a diagnostic; (iii) crisp-term interval ablation.

**Risks.**
- The spread across 5 retrieved sentences is a noisy proxy for concept uncertainty, and a null result is plausible given the null ν result. Frame it as an exploratory analysis labelled post-hoc, as the paper already does for P1-P9.
- Only C13 and C04 appear in the tree, so the FOU effect is limited to 2 concepts.

**Effort.** About 6-8 working days (interval propagation, tests, evaluation, 0.5 page of text).

**Weakness fixed.** Elementary propositions (adds a non-trivial one); typed abstention null (replaces it with a principled alternative); fuzziness only beats its own crisp version (adds a mechanism that crisp trees lack by construction). It does not fix rule-base collapse.

---

## Candidate 3. Conformal prediction and risk-controlled selective prediction with the FDT

**What it is.** Split/cross-conformal prediction gives set-valued outputs with marginal (or class-conditional) coverage under exchangeability. In binary classification the output is {0}, {1}, {0,1} (ambiguity) or the empty set (outlier-like), which maps onto the Dubuisson-Masson ambiguity/distance split. A separate line gives risk guarantees for the abstention threshold itself.

**Key references.**
- Lei, "Classification with confidence", Biometrika 101(4):755-769, 2014, DOI 10.1093/biomet/asu038; per a search summary it covers the reject case as outputting the whole label set ([IDEAS record](https://ideas.repec.org/a/oup/biomet/v101y2014i4p755-769..html); full text not read **[UNVERIFIED]**). Sadinle, Lei & Wasserman, "Least ambiguous set-valued classifiers with bounded error levels", JASA ([arXiv 1609.00451](https://arxiv.org/abs/1609.00451)): minimizes expected set size under coverage; the optimal classifier can return the empty set, and the authors offer two fixes.
- Geifman & El-Yaniv, "Selective classification for deep neural networks", NeurIPS 2017 ([arXiv 1705.08500](https://arxiv.org/abs/1705.08500)): thresholds a confidence score so that test error stays at or below a target r* with probability at least 1−δ (0/1 loss only).
- Angelopoulos, Bates, Fisch, Lei & Schuster, "Conformal Risk Control", ICLR 2024 ([arXiv 2208.02814](https://arxiv.org/abs/2208.02814)): controls the expected value of a monotone loss; reduces to split conformal for miscoverage loss.
- Fuzzy + conformal: Fumanal-Idocin & Andreu-Perez 2025 (above): nonconformity = 1 − score for the true class, cross-conformal over K folds, rule-wise conformal, GA fitness with set-size penalty. They note tree outputs "don't fit conformal prediction directly" (per a search summary of their paper). Ex-Fuzzy documents a [`ConformalFuzzyClassifier`](https://fuminides.github.io/ex-fuzzy/user-guide/conformal-learning.html). A separate "fuzzy prediction sets" line ([arXiv 2509.13130](https://arxiv.org/abs/2509.13130)) uses "fuzzy" for element-specific confidence levels, with a link to e-values, and is not fuzzy logic.
- Conformal for NLP is surveyed in [arXiv 2405.01976](https://ar5iv.labs.arxiv.org/html/2405.01976). I found no conformal or risk-controlled study on legal judgment prediction (search-based).

**Pipeline fit.** The FDT's class memberships sum to 1, so 1 − μ_true is a natural nonconformity score. Plan:
1. Class-conditional (Mondrian) split conformal. Calibrate with cross-conformal on train+dev folds instead of the 994-case dev set alone: dev was used for pruning and exponent selection, which weakens exchangeability, and with about 497 cases per class coverage fluctuates by roughly ±2 points (my back-of-envelope estimate).
2. Check empirical coverage on test (1,517).
3. Report singleton rate, empty rate and average set size at several α, for fuzzy FDT vs crisp FDT vs sparse LR/GBM. The crisp tree has only 9 distinct confidence values vs 1,515 for the fuzzy tree (`\NDistinct*` macros), so its sets should be coarse: this restates the fuzzy-vs-crisp AURC result as a guaranteed-efficiency gap. This is a hypothesis; I have not run it.
4. Also report the guaranteed selective-risk operating point (Geifman & El-Yaniv or conformal risk control): "at ≤ x% error among answered cases with 1−δ confidence, the fuzzy model answers y% of cases".

**Caveats.**
- With 63% accuracy, 90% coverage sets will be almost all {0,1}. Useful sets appear at α around 0.3-0.4, which approaches the plain classifier. The risk-control formulation is more informative than set size here.
- The guarantee is marginal, not conditional, and assumes exchangeability between calibration and test. Train is 38% accepted while dev and test are 50/50, so calibrate only on balanced data or use class-conditional calibration. Dev and test come from the same IL-TUR release (with the known overlap issue), so state the assumption.
- Novelty is bounded by Fumanal-Idocin & Andreu-Perez 2025 (a preprint, but by a group active in FUZZ-IEEE-adjacent venues). Cite it and differentiate: tree with certainty factors and class-balanced memberships, text/legal domain, large benchmark, crisp-vs-fuzzy efficiency comparison.

**Effort.** About 3-5 days.

**Weakness fixed.** "Abstention has no guarantee" and "AURC is the only metric". It does not address elementary propositions or rule-base collapse.

---

## Candidate 4. Learned or optimised membership functions

**What it is.** Replace fixed quantile peaks (0.05/0.5/0.95) with data-driven partition parameters.

**Key references.**
- The closest and most recent: Fumanal-Idocin, Fernandez-Peralta & Andreu-Perez, "A Fast Interpretable Fuzzy Tree Learner" ([arXiv 2512.11616](https://arxiv.org/abs/2512.11616), Dec 2025). It uses 3 trapezoidal terms (Low/Medium/High) at training quantiles, a greedy tree, and a cyclic one-parameter-at-a-time optimisation of trapezoid parameters against a separability index, run once per CV training fold. The authors say it may converge to local optima, improved accuracy on 5 of 10 UCI datasets, and slightly lowered it on 2. This is almost the same fixed-quantile design as ours, so a reviewer who knows it may ask about the partition choice. It does not learn the number of terms and does not use gradient learning.
- Gradient-trained fuzzy systems: Cui, Wu & Huang, "Optimize TSK fuzzy systems for classification problems: mini-batch gradient descent with uniform regularization and batch normalization", IEEE Trans. Fuzzy Syst., Dec 2020, DOI 10.1109/TFUZZ.2020.2967282 ([arXiv 1908.00636](https://arxiv.org/pdf/1908.00636)). My query had the wrong authors; these are the authors on the arXiv and IEEE records. A 2026 SoftTri smooth triangular MF paper exists ([arXiv 2609.20194](https://arxiv.org/pdf/2609.20194), seen only as a search hit **[UNVERIFIED]**).
- Genetic/optimised partitions for fuzzy trees: OFP-CLASS (fuzzy tree proposes cut points, a GA tunes the fuzzy sets; checks completeness and strong-partition properties; [SciTePress 2010](https://scitepress.org/Papers/2010/30527/pdf/index.html)) and "Genetically Optimized Fuzzy Decision Trees", IEEE Trans. SMC-B, 2005. A 1999 FUZZ-IEEE paper tunes histogram-derived MFs by GA. All older; I found no 2022-2024 equivalent in one search.
- Rule learners: FURIA (Hühn & Hüllermeier, Data Min. Knowl. Discov. 19(3):293-319, 2009; [record](https://epub.ub.uni-muenchen.de/91489/)) learns fuzzified rule intervals (trapezoids per rule) and offers rule stretching or refraining from classifying uncovered cases (per a search summary of the Weka documentation).

**Done for text/legal?** Not found.

**Pipeline fit.** A cheap version: dev-tuned peak quantiles and number of terms, with Ruspini constraints preserved (3 vs 5 terms; peaks at 0.05/0.5/0.95 vs 0.1/0.5/0.9 vs 0.25/0.5/0.75). Gradient or GA tuning of the 6 parameters for C13 and C04 is feasible, but there is little headroom: C13 alone gives 63.3%, matching the tree.

**Effort.** 2-3 days for the sensitivity grid; 5-7 days for gradient or GA tuning.

**Weakness fixed.** "No learned membership functions". Low novelty gain; best used as a sensitivity table, which preempts the reviewer comment. Be careful to keep any tuning on dev only and label it post-hoc.

---

## Candidate 5. Interpretability quantification

**What it is.** Replace "7 rules over 2 concepts" with indices from the fuzzy-interpretability literature, plus a stability measure.

**Key references.**
- Gacto, Alcalá & Herrera, "Interpretability of linguistic fuzzy rule-based systems: An overview of interpretability measures", *Information Sciences* 181(20):4340-4360, 2011, DOI 10.1016/j.ins.2011.02.021 ([record](https://sci2s.ugr.es/node/39)). The taxonomy has two axes, complexity vs semantics and rule base vs fuzzy partition, giving four quadrants. Q1 (RB complexity): number of rules, conditions per rule. Q2 (partition complexity): number of terms, features. Q3 (RB semantics): consistency, transparency, cointension. Q4 (partition semantics): completeness, normalisation, distinguishability, complementarity. The authors note there is no widely accepted semantic measure.
- Gacto, Alcalá & Herrera, IEEE Trans. Fuzzy Syst. 18(3):515-531, 2010, DOI 10.1109/TFUZZ.2010.2041008 ([PDF](https://sci2s.ugr.es/sites/default/files/files/ScientificImpact/2010%20-%20Gacto_Alcala_Herrera%20-%20IEEETFS%20(GM3M%20Interpretability%20Index).pdf)): an index aggregating three metrics to preserve semantic interpretability while tuning MFs. I confirmed only the abstract-level description.
- Zhou & Gan, "Low-level interpretability and high-level interpretability: a unified view of data-driven interpretable fuzzy system modelling", *Fuzzy Sets and Systems* 159(23):3091-3131, 2008 ([record](https://repository.essex.ac.uk/4133/)).
- Alonso Moral, Castiello, Magdalena & Mencar, *Explainable Fuzzy Systems*, Springer SCI 970, 2021, DOI 10.1007/978-3-030-71098-9 ([Springer](https://link.springer.com/book/10.1007/978-3-030-71098-9)); includes a chapter revisiting interpretability indexes.
- Nauck, "Measuring interpretability in rule-based classification systems", FUZZ-IEEE 2003, vol. 1, pp. 196-201, DOI 10.1109/FUZZ.2003.1209361 ([Crossref](https://api.crossref.org/works/10.1109%2FFUZZ.2003.1209361)). A later source gives the example "Nauck index = comp × cov × part = 0.5", but I could not read the original formula, so check the definitions before use **[UNVERIFIED]**.
- A generic, directly computable score: Margot & Luta, "A New Method to Compare the Interpretability of Rule-based Algorithms" ([arXiv 2004.01570](https://arxiv.org/abs/2004.01570)): predictivity, q-stability (Dice overlap of the discretised rule sets learned on two independent samples) and simplicity (sum of rule lengths, relative to the simplest algorithm); equal-weight average. The score is meaningful only relative to the other algorithms compared.

**Done for text/legal?** Not found (nothing searched specifically).

**Pipeline fit.** `results/interpretability.csv` already holds n_rules = 7, mean rule length 1.86, depth 2, n_concepts_used 2, n_conditions 6, explanation_size 1.74, and the CART and sparse-LR complexities (4 and 8; the CSV does not define the unit). Additions:
- Q4 partition properties (all hold by construction for Ruspini terms; note the Ruspini partition fails "distinguishability" in the strict-disjointness sense by design, a standard trade-off).
- Rule-set stability across the 5×2cv or bootstrap folds already used in the project (Margot-Luta q-stability).
- Ablation: report these for the crisp FDT and for a 5-term variant.

**Risk.** With 2 concepts, "interpretable" is trivially true. The stability metric could reveal that the second concept's rules are unstable, which is useful honesty and consistent with the C13-dominance story.

**Effort.** About 2 days.

**Weakness fixed.** "No interpretability metric" and "hand-waving". Low novelty, but nearly expected in a fuzzy paper.

---

## Candidate 6. Fuzzy / neuro-symbolic concept bottlenecks (positioning, not a method addition)

**What exists.**
- Deep Concept Reasoner: Barbiero et al., "Interpretable Neural-Symbolic Concept Reasoning", ICML 2023, PMLR 202:1801-1825 ([arXiv 2304.14068](https://arxiv.org/abs/2304.14068)). A network builds rule structures from concept embeddings and the rules are executed on concept truth degrees. The abstract page does not itself say "fuzzy"; the CLMN abstract describes this line as using continuous fuzzy logics.
- CLMN: Yibo Yang, "CLMN: Concept based Language Models via Neural Symbolic Reasoning" ([arXiv 2510.10063](https://arxiv.org/abs/2510.10063), Oct 2025). The abstract says concepts are continuous embeddings and fuzzy-logic reasoning learns concept-interaction rules, for NLP. I read the abstract only; datasets are not named there. It does not mention abstention or legal text. (The earlier assessment flagged this item as unchecked; it exists and the arXiv ID is correct.)
- LogicCBMs: Vemuri et al., WACV 2026 ([arXiv 2512.07383](https://arxiv.org/abs/2512.07383)): differentiable logic operations over concepts; vision benchmarks; the abstract does not say fuzzy.
- Probabilistic CBMs: Kim et al., ICML 2023 ([arXiv 2306.01574](https://arxiv.org/abs/2306.01574)): concept-level uncertainty as probabilistic embeddings, and class uncertainty derived from concept uncertainty. This is the closest conceptual match to candidate 2 and a natural citation for "per-concept uncertainty feeding class-level uncertainty".
- Text CBMs: Text Bottleneck Models (Ludan et al.) and LICEM (De Santis et al., ECML-PKDD 2025 journal track) per a search summary; I did not open them **[UNVERIFIED]**.
- No fuzzy CBM with named linguistic terms on a Ruspini partition for text found (search-based).

**Positioning claim that survives.** Neural-symbolic CBMs learn soft logic over embeddings. This paper uses frozen concept scores, linguistic terms on a Ruspini partition, and a readable rule base with certainty-factor voting and a membership-based abstention; no one in the results above does abstention, interval-valued inputs, or crisp-vs-fuzzy risk-coverage analysis. One related-work paragraph and a sentence on why a neural-symbolic baseline was not used is enough. An optional "DCR-lite" baseline (learned product-t-norm gates over the 16 scores) would take about a week and the project already has ANFIS and soft fuzzytree baselines, so I do not recommend it.

**Effort.** 0.5 day (text only).

**Weakness fixed.** Reviewer asks about relation to concept-bottleneck and neuro-symbolic work.

---

## Ranked recommendation

Scores are my judgment on a 1-5 scale. Rank follows novelty gain × feasibility; the first two tie at 13.5 and are separated by the number of listed weaknesses addressed.

| Rank | Addition | Novelty gain at FUZZ-IEEE | Feasibility (6 wk, laptop/Colab) | Product | Weaknesses fixed | Main risk |
|---|---|---|---|---|---|---|
| 1 | Candidate 2: interval-valued / non-singleton fuzzification from top-m NLI spread, interval-dominance abstention, Prop. 3 sketch | 4.5 | 3 (needs stored pairs file) | 13.5 | Elementary props, null typed abstention, "fuzziness only beats crisp" | Empirical null; noisy spread proxy |
| 2 | Candidate 3: Mondrian/cross-conformal sets plus guaranteed selective risk, fuzzy vs crisp efficiency | 3 | 4.5 | 13.5 | No guarantee, AURC-only evidence | Sets uninformative at 63% accuracy; precedent 2025 |
| 3 | Candidate 5: interpretability table (Gacto quadrants, Nauck/Margot-Luta stability) | 2.5 | 5 | 12.5 | No interpretability metric | Trivial with 2 concepts |
| 4 | Candidate 1(b): concept-space distance reject (2-D reject region) | 3 | 3.5 | 10.5 | Typed abstention null | Close precedent (Nojima 2023); may add nothing |
| 5 | Candidate 4: MF sensitivity grid, optional tuning | 2 | 4 | 8 | No learned MFs | Low headroom (C13 ceiling) |
| 6 | Candidate 6: CBM positioning paragraph | 1.5 | 5 | 7.5 | Positioning only | None |

**Suggested 6-week plan (about 3 weeks of work, my estimate):** stored-pairs check and interval propagation (week 1-2), conformal and selective-risk analysis (week 3), interpretability table plus MF sensitivity (week 4), with the remaining time for the page cut from the earlier report's blocker list. The paper's 6-page limit is the binding constraint: each addition needs about a half-page and a table, so drop or move something (for example the typed-score material) to make room.

## Unverified items to check before citing

- Mouzouris & Mendel 1997 author list and pages; Mendel 2017 second edition.
- Ishibuchi & Nii 1998 reject-option paper; Nojima & Ishibuchi 2023 (only a related abstract read).
- Senge et al. 2014 (full text unavailable); Shaker & Hüllermeier formula exponents appear swapped in the HTML extraction.
- Nauck 2003 index definition; Gacto 2010 index components beyond the abstract.
- Lei 2014 treatment of reject (second-hand summary).
- FuzzySentClass (FUZZ-IEEE 2023), SoftTri (arXiv 2609.20194), Text Bottleneck Models, LICEM: seen only in search results.
- Existence of the stored `pairs` parquet on the user's machine; Colab runtime if NLI must be rerun.
- All effort estimates and the Prop. 3 derivation are mine and have not been checked or run.
