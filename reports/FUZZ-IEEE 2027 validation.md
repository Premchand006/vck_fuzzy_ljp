# FUZZ-IEEE 2027: idea validated, three additions to make it stronger

Synthesis of four research notes written 2026-12-01, in [research_notes/FUZZ-IEEE 2027 validation/](../research_notes/FUZZ-IEEE%202027%20validation/). Each claim is cited there:

- [venue_bar.md](../research_notes/FUZZ-IEEE%202027%20validation/venue_bar.md): official call for papers, special sessions, base rate of accepted papers, rejection risks.
- [fuzzy_method_additions.md](../research_notes/FUZZ-IEEE%202027%20validation/fuzzy_method_additions.md): fuzzy-methodology candidates, ranked.
- [legal_nlp_additions.md](../research_notes/FUZZ-IEEE%202027%20validation/legal_nlp_additions.md): data, forecasting and concept-validation candidates, and whether the data defects were already known.
- [hybrid_abstention_additions.md](../research_notes/FUZZ-IEEE%202027%20validation/hybrid_abstention_additions.md): hybrid with InLegalBERT, metrics, calibration and risk control, with a post-hoc test preview.

## Verdict

**The topic fits FUZZ-IEEE 2027. The contribution type is borderline.** The call covers fuzzy machine learning, explainability and fuzzy NLP. The closest special sessions are **SS10 "Fuzzy machine learning"**, whose scope names fuzzy decision trees and interpretability, and **SS07 "Fuzzy Foundation Models"**, which covers retrieval, uncertainty and explainability. No accepted FUZZ-IEEE paper from 2022–26 uses concept bottlenecks or selective prediction, so the angle is new to the venue. But most accepted papers propose a new method, and this draft's only win for fuzziness is over its own crisp tree. Acceptance cannot be guaranteed. The plan below targets the three risks a fuzzy-systems reviewer is most likely to raise:

1. **Fuzziness looks incidental.** One concept dominates, and the only fuzzy win is against the draft's own crisp tree.
2. **There is no new fuzzy method or theory.** Both propositions are elementary, and the typed abstention is null by construction.
3. **Interpretability is not measured in the community's terms.**

## The three additions

### 1. Interval-valued concept inputs, giving abstention that the margin cannot express

The concept score currently takes the maximum NLI support over the top-5 sentences and throws away how much those sentences disagree.

- **Change.** Make each concept an interval, from the minimum to the maximum support or from a quantile band, and propagate it through the tree as an interval-valued (or non-singleton) fuzzy input. Class memberships then become intervals, and a case can abstain because its *input is uncertain*, not only because the two classes are close.
- **Why it works.** This is the only candidate signal that escapes Proposition 2. It supports a genuine new proposition, roughly: "interval width orders cases differently from the margin". Both the leaf-support and rule-conflict signals already exist in `src/abstain/scores.py` and were null. Under Proposition 1, "no rule fires" can never happen. So a non-margin signal has to come from the input.
- **Precedent.** Interval-valued fuzzy decision trees and rule systems exist only on tabular data: IIVFDT 2012, IVTURS 2013, and Fumanal-Idocin & Andreu-Perez 2025. Nothing was found on text or legal data.
- **Cost.** About 1.5–2 weeks. The per-sentence NLI supports from `score_tier1.py` can be reused, so the NLI does not need to be re-run, provided the pairs parquet is still on Drive.
- **Risk.** It may come out null, as the evidence signal did. A null result still matters, because it completes the "where does fuzziness help" story. Run it as a labelled post-hoc analysis.
- **Fixes risks 1 and 2.**

### 2. A fuzzy second opinion on InLegalBERT, with hardened selective-prediction metrics

- **Protocol.** Keep InLegalBERT's predictions. Rank and abstain using its confidence combined with the FDT's signed support for the predicted class, and attach the FDT's typed reason (conflict, low evidence or low margin) to each abstention.
- **Why it works.** Because the predictions are identical, accuracy is identical too, which removes the "AURC across models of different accuracy" objection. It answers "why not just use InLegalBERT?" with "use both".
- **Test preview (post hoc, not for tuning).** AURC falls from 0.201 to 0.183, a gain of +0.018 (CI [+0.005, +0.032]); AUGRC falls from 0.125 to 0.114.
- **Caveat to state honestly.** Sparse LR (0.185) and HGB (0.188) give almost the same gain, and crisp CART gives none. Frame it as a graded concept bottleneck adding value to a transformer. The fuzzy-specific parts are the readable typed reason and the crisp-vs-graded contrast. Addition 1 is what could make it fuzzy-specific.
- **Must-haves.**
  - Use AUGRC (Traub et al., NeurIPS 2024) as the primary metric, alongside AURC, E-AURC and risk@coverage with bootstrap CIs.
  - Include a dev-calibrated and bias-corrected InLegalBERT baseline. Bias correction alone gets close (0.1845, fitted in-sample on test). Temperature scaling leaves binary AURC unchanged; this was checked numerically.
  - Add a risk-controlled threshold on dev (Geifman/El-Yaniv or Learn-then-Test), about 1–2 days, for a guaranteed error at a chosen coverage.
- **Cost.** About 1 week. The parameter-free version runs now from `results/test_predictions.parquet`. The dev-calibrated version needs `features/` and `models/` restored from Drive (CPU only).
- **Fixes the "why fuzzy, why not InLegalBERT" objection.**

### 3. A pre-decision test that turns the main finding into evidence

The headline finding is that case-profile concepts carry almost no signal and the model reads the court's own reasoning. Right now that is an inference. Test it directly:

- **(a) Within ILDC.** Score concepts on facts-only text, using the first segment or LLM-extracted facts. No rhetorical-role tagger covers ILDC, so use position or an LLM.
- **(b) Frozen pipeline on FIRAC-APPEALS.** FIRAC-APPEALS (NLLP 2026, CC-BY-4.0) has a Supreme Court test set of 1,441 cases from July 2024 to May 2026. It cannot overlap ILDC, which ends in 2020, so it also gives a temporal external-validity check.
- **What to expect.** Near-chance results, about 55–62%, in line with earlier facts-only ILDC work (Nigam & Deroy 2023). That outcome is the point: it pre-empts the "categorisation, not forecasting" critique (Medvedeva & McBride, NLLP 2023).
- **Cost.** About 1–1.5 weeks.
- **Fixes external validity, and makes the "what does it read" claim a tested result.**

## Must-do fixes before any addition

- **Cut to 6 pages.** The limit includes references and appendices, and changing the template can lead to desk rejection. The compiled PDF is currently 7 pages.
- **Correct the data-defect claim.** NyayaAnumana (COLING 2025, §8.1) already reports the "co."/"no." → "company"/"number" substitution. Cite it, and claim only the quantification and the deterministic repair. No public report was found of `single_dev` containing the whole test set, or of the 40 near-duplicates; those remain new.
- **Add the missing related work.** Cite recent FUZZ-IEEE fuzzy-rule and fuzzy-tree work by Ducange/Marcelloni and Fumanal-Idocin. On Indian legal abstention, cite Santra et al. (arXiv 2606.20929), NyayaReasoner and FERL (arXiv 2608.05859). The claim "first fuzzy concept model on ILDC" survives; "first abstention on ILDC" does not.
- **Add a small interpretability table.** Use the Gacto et al. 2011 quadrants (rules, conditions, rule length, partition integrity) for the FDT against crisp CART. It is a cheap answer to risk 3 (about 2 days).
- **Disclose AI-generated text,** as the 2027 call for papers requires.

## Rejected or deprioritised

- **Learned membership functions.** Fumanal-Idocin 2025 already uses almost the same quantile design. Run a sensitivity grid only.
- **A Qwen3-8B concept scorer, and a second-annotator kappa study.** Both are worthwhile if time allows, but neither fixes a fuzzy-reviewer risk.
- **Porting to ECtHR.** It takes about 2 weeks, and its facts are written after the decision.

Fallbacks if the paper is rejected: the FUZZ-IEEE Companion Proceedings (3-page short paper), and a route to IEEE Transactions on Fuzzy Systems.
