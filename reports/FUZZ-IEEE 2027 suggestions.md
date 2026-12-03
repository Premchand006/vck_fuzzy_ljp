# Suggestions for the FUZZ-IEEE 2027 submission

**Status:** proposal, not yet started · **Written:** 1 December 2026 · **Deadline:** 15 January 2027 (full paper, 6 pages including references)

This document proposes three additions to the paper *What Does a Fuzzy Concept Bottleneck Read?* and a plan to finish them before the deadline. The evidence behind each claim is in the research notes listed under [Sources](#sources).

## Summary

The paper fits FUZZ-IEEE 2027, but as drafted it is a borderline accept. Fuzzy machine learning, explainability and fuzzy NLP are named topics. No FUZZ-IEEE paper from 2022–26 uses concept bottlenecks or selective prediction, so the angle is new to the venue. The weakness is the contribution type: most accepted papers propose a method, and our only result in favour of fuzziness is against our own crisp tree.

We propose three additions, each aimed at a likely reviewer objection:

| # | Addition | Objection it answers | Effort |
|---|---|---|---|
| 1 | Interval-valued concept inputs, with abstention on input uncertainty | "Fuzziness is incidental; there is no new fuzzy method" | 1.5–2 weeks |
| 2 | A fuzzy second opinion on InLegalBERT, with stronger abstention metrics | "Why not just use InLegalBERT?" | ~1 week |
| 3 | A test on text written before the decision (facts-only ILDC and FIRAC-APPEALS) | "This is categorisation, not prediction"; external validity | 1–1.5 weeks |

All three fit in the time left, with about a week of slack. The binding constraint is page space, not time: the draft is already 7 pages against a 6-page limit.

## Where the draft stands

**Strengths to keep:**
- a pre-registered protocol with Holm correction and a single locked test run;
- leakage and dominance audits;
- a crisp-vs-fuzzy ablation (accuracy unchanged, AURC +0.047, 95% CI [+0.029, +0.065]);
- data-release findings that are new: the IL-TUR `single_dev` split contains the whole test set, and 40 test judgments are near-duplicates of training documents.

**Likely reviewer objections, most serious first:**
1. **Fuzziness looks incidental.** One concept (C13) drives almost all predictions. The fuzzy tree beats only its own crisp version; sparse LR and gradient boosting match its AURC.
2. **There is no new method or theory.** Propositions 1 and 2 are elementary, and the typed abstention score is null by construction, since the development set chose (a, b) = (0, 0).
3. **Interpretability is claimed but not measured** in the terms the fuzzy-systems community uses.
4. **The paper is one page over the limit.** Changing the template can lead to desk rejection.

## Suggestion 1: interval-valued concept inputs

**What.** Each concept score currently keeps only the maximum NLI support over the top-5 retrieved sentences and discards how much those sentences disagree. Instead, represent each concept as an interval, for example the minimum and maximum support, or a quantile band. Propagate the interval through the multiway tree as an interval-valued, non-singleton fuzzy input. Class memberships then become intervals. A case can then be rejected because its *input is uncertain*, not only because the class memberships are close.

**Why.**
- This is the only candidate signal that falls outside Proposition 2. With two classes and point inputs, every confidence score built from the memberships ranks cases the same way as the margin.
- The two signals we already tested, rule conflict and leaf support (`src/abstain/scores.py`), were both null.
- Under Proposition 1, the rule activations always sum to 1, so "no rule fires" can never trigger a reject.
- A signal that adds something beyond the margin therefore has to come from the input. This gives the paper a new fuzzy component and a new proposition, roughly "interval width is not a monotone function of the margin".

**Novelty.** Interval-valued fuzzy decision trees and rule systems exist for tabular data: IIVFDT (Sanz et al., 2012), IVTURS (Sanz et al., 2013), and Fumanal-Idocin & Andreu-Perez (2025). We found no application to text or legal data.

**How.**
- Reuse the per-sentence NLI supports already produced by `score_tier1.py` (restore the pairs file from Drive). No new NLI run is needed.
- Implement interval firing strengths and interval class memberships.
- Score abstention by interval width combined with the margin.
- Choose all parameters on the development set only.

**Risk.** It may be null, as the evidence signal was. Then it becomes one sentence: "input uncertainty adds nothing beyond the margin either". That still completes the *where does fuzziness help* story.

**Done when:**
- AUGRC and AURC are reported for the margin alone and for margin with interval width, with paired bootstrap CIs;
- the proposition is stated and proven;
- one example shows a case rejected for input uncertainty, with its evidence sentences.

## Suggestion 2: a fuzzy second opinion on InLegalBERT

**What.** Keep InLegalBERT's predictions unchanged. Rank cases for abstention using InLegalBERT's confidence combined with the fuzzy tree's signed support for the predicted class. Attach the tree's typed reason (conflict, low evidence or low margin) to each abstention.

**Why.** Accuracy stays identical, so the comparison avoids the known problem of comparing AURC across models with different accuracy. It answers "why not just use InLegalBERT?" with "use both". It also delivers the "future work" item already in our conclusion.

**Early evidence.** On the test set (post hoc, not used for any choice), AURC falls from 0.201 to 0.183. The gain is +0.018, 95% CI [+0.005, +0.032]. AUGRC falls from 0.125 to 0.114.

**Caveat to report honestly.**
- Sparse LR (0.185) and gradient boosting (0.188) give almost the same gain, and crisp CART gives none (0.1995). On its own, this addition shows that a graded concept model helps a transformer, not that fuzziness does.
- The fuzzy-specific parts are the readable abstention reason and the crisp-vs-graded contrast, plus Suggestion 1 if the interval width adds a gain over sparse LR.

**Required controls and metrics:**
- **Primary metric:** AUGRC (Traub et al., NeurIPS 2024), alongside AURC, E-AURC and risk at 80% coverage, all with bootstrap CIs.
- **Calibrated baseline:** InLegalBERT with dev-fitted bias correction. Bias correction alone reaches AURC 0.1845 when fitted on test, so this baseline is mandatory. Temperature scaling does not change binary AURC; we checked this numerically.
- **Guaranteed threshold:** a dev-set threshold that guarantees a chosen error rate (Geifman & El-Yaniv, or Learn-then-Test), about 1–2 days of work.

**How.** The parameter-free version runs now from `results/test_predictions.parquet`. The dev-calibrated version needs the dev InLegalBERT probabilities and FDT dev scores, which live in the git-ignored `features/` and `models/` folders. Restore them from Drive; everything runs on CPU.

## Suggestion 3: test on text written before the decision

**What.**
- **(a) Facts-only ILDC.** Score the 16 concepts on the facts portion of each ILDC judgment only, taken from the first segment or extracted by an LLM. No rhetorical-role tagger covers ILDC.
- **(b) FIRAC-APPEALS.** Apply the frozen pipeline to FIRAC-APPEALS (NLLP 2026, CC-BY-4.0). Its Supreme Court test set has 1,441 cases from July 2024 to May 2026, so it cannot overlap ILDC, which ends in 2020.

**Why.**
- Our main finding, that the model reads the court's own reasoning and that case-profile concepts carry almost no signal, is currently an inference. This tests it directly.
- It answers the "categorisation, not prediction" critique (Medvedeva & McBride, NLLP 2023).
- It adds a check on cases from a later period.
- Prior facts-only ILDC work reports about 55–62% accuracy (Nigam & Deroy, 2023). A near-chance result is the expected and informative outcome.

**How.** Run the NLI scoring on Colab in the background during week 1. Keep the concept inventory frozen (SHA-256 unchanged).

**Lowest priority of the three.** It does not address the fuzzy-reviewer objections. If space runs out, drop it first and move it to a short NLLP 2027 note together with the data-release findings.

## How the three fit together

- **1 and 2 depend on each other.** Suggestion 2's weakness, that sparse LR helps as much, is exactly what Suggestion 1 can fix. If interval width adds a gain over sparse LR on top of InLegalBERT, the second opinion becomes specifically fuzzy. Both use the same evaluation code (AUGRC, bootstrap, guaranteed threshold); build it once.
- **3 is only loosely connected.** It supports the main finding, not the fuzzy contribution. It shares the scoring pipeline: if per-sentence supports are stored for FIRAC, interval inputs come free there too.
- **Together they make one story:** where fuzziness helps (graded terms, uncertain inputs, on top of a strong model) and what signal exists before a decision is written.

## Plan

| Dates | Work |
|---|---|
| 1–7 Dec | Restore `features/` and `models/` from Drive. Write the pre-registration addendum. Build the shared evaluation code. Run Suggestion 2 with the calibrated baseline. Start the facts-only and FIRAC NLI scoring on Colab. |
| 8–21 Dec | Suggestion 1: interval inputs, propagation through the tree, the proposition, and its integration into Suggestion 2. |
| 22–28 Dec | Suggestion 3 analysis. Interpretability table. |
| 29 Dec – 4 Jan | Rewrite and cut to 6 pages. |
| 5–15 Jan | Internal review, anonymisation, AI-use disclosure, submission. Buffer for the holidays. |

**Ground rules:**
- **Pre-register before running.** Add an addendum to `docs/preregistration.md` and an entry in `docs/decisions.md` for each addition: the hypothesis, metric, test, and the rule that all selection uses the development set only. Label every result as post hoc relative to the original registration. The paper's credibility rests on its rigour.
- **Decide outcomes in advance.** If Suggestion 1 is null, it becomes one sentence in the paper and Suggestion 2 is framed as concept-model value. If FIRAC is delayed past 28 December, drop Suggestion 3.

## Page budget

Three new results need about 1.5 columns, and the draft is already about one page over. Proposed cuts:

| Cut | Approximate saving |
|---|---|
| Typed-abstention material (Eq. 2, κ and ν, H3 discussion) reduced to one sentence; Suggestion 1 replaces it | ~0.5 column |
| Expert alignment (Section VI-E) reduced to one sentence: exploratory and null | ~0.3 column |
| Fig. 3 (near-duplicates) folded into the "Acc (dedup)" column of Table I | ~0.4 column |
| Introduction sentences on neural and fuzzy uses in other domains (refs [4], [5], [8], [9]) merged into one sentence, keeping the citations | ~0.15 column |
| Suggestion 3 shown as two rows added to Fig. 6, not as a new section | — |

## Must-do fixes, whatever we add

- **Cut to 6 pages,** references and appendices included. Do not modify the IEEE template.
- **Correct the data-defect claim.** The "co?"/"no?" → "company"/"number" substitution is already reported in NyayaAnumana (Nigam et al., COLING 2025, §8.1). Cite it and claim only our measurement and the deterministic repair. The `single_dev`-contains-test and near-duplicate findings had no public report we could find.
- **Add the missing related work:**
  - recent FUZZ-IEEE fuzzy-rule and fuzzy-tree papers by Ducange, Marcelloni and colleagues, and by Fumanal-Idocin;
  - Indian legal abstention work: Santra et al. (arXiv 2606.20929) and NyayaReasoner (already ref [18]);
  - FERL (arXiv 2608.05859).

  "First fuzzy concept model on ILDC" still holds. "First abstention on ILDC" does not.
- **Add a small interpretability table.** Use the Gacto, Alcalá & Herrera (2011) measures for the fuzzy tree against crisp CART: number of rules, conditions, mean rule length, and partition integrity. About 2 days of work.
- **Disclose any AI-generated text,** as the FUZZ-IEEE 2027 call for papers requires.
- **Choose the track deliberately.** Consider **SS10 "Fuzzy machine learning"**, whose scope names fuzzy decision trees and interpretability, or **SS07 "Fuzzy Foundation Models"**, which covers retrieval, uncertainty and explainability. Otherwise use the regular track. Avoid SS13 ("Law, Policy and Regulation"), which is about regulating AI.

## Not recommended now

- **Learned or optimised membership functions.** Fumanal-Idocin (2025) already uses an almost identical quantile design. A small sensitivity grid is enough.
- **An LLM concept scorer (Qwen3-8B) and a second-annotator agreement study.** Both are useful, but neither addresses a fuzzy-reviewer objection. Keep them for a journal version.
- **Porting to ECtHR.** It takes about 2 weeks, and ECtHR fact sections are written after the decision.

**Fallbacks if the paper is not accepted:** the FUZZ-IEEE 2027 Companion Proceedings (3-page short paper), and an extended version for IEEE Transactions on Fuzzy Systems.

## Sources

- [Venue fit and acceptance bar](../research_notes/FUZZ-IEEE%202027%20validation/venue_bar.md): official call for papers, special sessions, accepted-paper base rate, reviewer risks.
- [Fuzzy-method additions](../research_notes/FUZZ-IEEE%202027%20validation/fuzzy_method_additions.md): interval-valued inputs, conformal prediction, interpretability measures, learned membership functions.
- [Hybrid and abstention additions](../research_notes/FUZZ-IEEE%202027%20validation/hybrid_abstention_additions.md): second-opinion protocol, AUGRC, calibration, guaranteed thresholds, post-hoc preview numbers.
- [Legal-NLP additions](../research_notes/FUZZ-IEEE%202027%20validation/legal_nlp_additions.md): FIRAC-APPEALS, facts-only inputs, novelty of the data defects, closest competing work.
- [Validation summary](FUZZ-IEEE%202027%20validation.md) and the earlier [conference-fit report](IEEE%20conference%20fit%20and%20deadlines.md).
