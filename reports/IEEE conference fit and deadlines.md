# Target FUZZ-IEEE 2027 before 15 January

**Yes, the project is good enough for an IEEE conference. The best venue is FUZZ-IEEE 2027, with full papers due 15 January 2027, about seven weeks after 29 November 2026.** FUZZ-IEEE 2027 runs 10–13 July 2027 in Sydney. Its call for papers names "fuzzy systems in social sciences and natural language processing", text mining and explainable AI as topics, so a fuzzy concept-bottleneck model for legal judgment prediction fits squarely within it ([FUZZ-IEEE 2027](https://attend.ieee.org/fuzz-2027/)). The paper will not win on accuracy. The fuzzy decision tree reaches 63.3% test accuracy, against 68.6% for the project's own InLegalBERT and about 76% for the best published ILDC_single model. Its case for acceptance rests on unusually strong rigor, a public-benchmark evaluation that earlier fuzzy legal work lacks, data-integrity findings about the IL-TUR release, and one clean result in favour of fuzziness. My judgment is that it is a borderline-to-probable accept at FUZZ-IEEE, and a likely accept at regional IEEE venues. The draft is not ready to submit today. It is probably 1–2 pages over the usual 6-page limit, it is not yet anonymised, and it omits the newest InLegalBERT results. Some IEEE-sponsored Indian conferences close sooner: INDIACom-2027 on 7 December and IATMSI-2027 on 20 December 2026. But they offer less reach and prestige, and the extra few weeks of FUZZ-IEEE runway are what this draft needs.

## The paper's value is rigor and diagnosis, not accuracy

The project is a pre-registered study on the public ILDC_single benchmark (Indian Supreme Court cases, binary accepted/rejected outcome). It does not propose a new state-of-the-art model. A frozen retrieve-then-NLI stack scores 16 author-defined legal concepts. A multiway fuzzy decision tree over Ruspini triangular partitions of those scores then makes the prediction, and the rule firing strengths drive abstention. The final model has **7 rules over just 2 concepts**. On the test set it scores **63.3% accuracy and 63.0 macro-F1**, statistically indistinguishable under McNemar from CART, random forest and TF-IDF baselines (64–65%). It trails InLegalBERT at **68.6%** ([paper/numbers.tex](../paper/numbers.tex); [paper/tables/T2_main.tex](../paper/tables/T2_main.tex)).

The external benchmark is less flattering. The best published ILDC_single model, XLNet+BiGRU, reports about **76.3% accuracy** ([sota2 leaderboard](https://sota2.com/research/sota/case-decision-prediction-on-ildc-single)). IL-TUR's hierarchical InLegalBERT reaches **81.3% macro-F1**, but it is trained on the larger ILDC_multi ([IL-TUR](https://arxiv.org/html/2407.05399v2)). The project's InLegalBERT reads only the last 512 tokens, predicts "accepted" for just 29–41% of a balanced test set, and has an ECE above 0.2. Reviewers will call it an under-strength baseline. IL-TUR itself reports that hierarchical chunk encoders beat last-512-token models ([IL-TUR](https://arxiv.org/html/2407.05399v2)).

The draft offsets these weaknesses in three ways:

- **Rigor.** The draft has pre-registered hypotheses with Holm correction, a test-label lock enforced in code, a single locked test run, frozen concept definitions, permutation and leakage audits, and post-hoc analyses clearly labelled as such ([docs/preregistration.md](../docs/preregistration.md); [tests/test_no_test_leak.py](../tests/test_no_test_leak.py)). Few legal judgment prediction papers do any of this.
- **Data-integrity findings that matter to the community.**
  - The IL-TUR `single_dev` split contains all 1,517 test documents.
  - Systematic "no?"→"number" text substitutions corrupt negation.
  - 40 test documents are near-duplicates of training documents. On the de-duplicated test set, TF-IDF+LR and the fuzzy tree tie at 63.5% ([docs/decisions.md](../docs/decisions.md)).
- **One clean pro-fuzzy result.** A crisp ablation leaves accuracy unchanged but worsens AURC (area under the risk-coverage curve) by **+0.047 [+0.029, +0.065]**. The fuzzy tree produces 1,515 distinct confidence values against the crisp tree's 9 ([paper/numbers.tex](../paper/numbers.tex)).

## Novelty is moderate for fuzzy-systems reviewers

The individual ingredients are all established: fuzzy decision trees, concept bottlenecks, selective prediction and the ILDC benchmark. The combination appears new. A search found no paper that applies a concept-bottleneck model to legal judgment prediction ([AnnoCaseLaw, arXiv 2503.00128](https://arxiv.org/abs/2503.00128v1)). Prior fuzzy legal models used small private datasets, for example Mukhopadhyay et al.'s 185 intellectual-property cases. So "the first linguistic, rule-based fuzzy concept model with abstention on a public Indian legal benchmark" is a defensible claim at a fuzzy venue. At an NLP venue the method novelty is low, and the audit is the stronger contribution.

Fuzzy-systems reviewers will also find weak spots:

- **Typed abstention is null by construction.** Dev tuning chose exponents (0,0), which reduces the score to the plain margin.
- **Neither proposition is new.** Proposition 1 (partition of unity) is a textbook fact, and Proposition 2 (margin and entropy are equivalent in the binary case) is elementary.
- **The rule base collapses to one concept.** The tree agrees with a single threshold on concept C13 ("court finds error below") on **94.5%** of cases. C13 alone gives 63.3% accuracy, and the other 15 concepts together give 53.8%.
- **Sparse LR beats the tree in cross-validation.** It is significantly better under 5×2cv (p = 0.026).
- **The AURC advantage is only over the crisp tree.** The tree's AURC (0.283) matches sparse LR and HistGradBoost, so fuzziness helps relative to its own crisp version but not relative to other smooth concept models ([paper/numbers.tex](../paper/numbers.tex)).

The draft also misses a closely related result. Concept erasure barely hurts ECtHR outcome models, which suggests they are "not reliably grounded in legal reasoning" ([Staliunaite et al., NLLP 2024](https://aclanthology.org/2024.nllp-1.20/)). That finding mirrors the project's concept-dominance diagnosis and should be cited. So should AnnoCaseLaw and recent Indian LJP systems such as NyayaAnumana/INLegalLlama ([arXiv 2412.08385](https://arxiv.org/html/2412.08385v1)) and NyayaRAG ([arXiv 2508.00709](https://arxiv.org/html/2508.00709v3)).

## FUZZ-IEEE 2027 is the best fit and the soonest flagship deadline

2026 was a WCCI year (FUZZ-IEEE 2026 ran inside WCCI in Maastricht), so in 2027 the IEEE Computational Intelligence Society (CIS) flagship conferences run separately with staggered deadlines ([WCCI 2026 FUZZ-IEEE](https://attend.ieee.org/wcci-2026/fuzz-ieee-2026)). FUZZ-IEEE comes first. Its official site was hard to read automatically, because each date sits above its label, so check the deadline by eye. IJCNN follows two weeks later; it lists interpretable and explainable AI and neuro-fuzzy systems as topics, and it is the only strong flagship alternative.

| Venue | Full-paper deadline | Notification | Dates and place | Fit | Source status |
|---|---|---|---|---|---|
| **FUZZ-IEEE 2027** | **15 Jan 2027** | 1 Apr 2027 | 10–13 Jul 2027, Sydney | Excellent: fuzzy NLP and explainable AI are named topics | Official site ([FUZZ-IEEE 2027](https://attend.ieee.org/fuzz-2027/)) |
| IJCNN 2027 | 31 Jan 2027 (time zone not stated) | 15 Mar 2027 | 14–18 Jun 2027, Cape Town | Very good if framed as interpretable NLP; 6 pages | Official CFP ([IJCNN 2027](https://ijcnn.org/2027/authors/call-for-papers)) |
| IEEE COMPSAC 2027 | ~31 Jan 2027 | ~7 Apr 2027 | 13–16 Jul 2027, Tokyo | Moderate, through its AI/data-science symposia | Aggregator only ([beri.net](https://www.beri.net/events/ieee-compsac-2027)) |
| IEEE CEC 2027 | 28 Feb 2027, no extensions | 7 Apr 2027 | 25–28 Jul 2027, Edinburgh | Weak: needs an evolutionary component | Official site ([CEC 2027](https://ieeecec.org/2027/)) |
| IEEE SMC 2027 | Estimated late Mar 2027 (SMC 2026 deadline was 22 Mar 2026) | — | ~Oct 2027 | Good: has fuzzy and XAI tracks | No 2027 CFP yet ([SMC 2026 CFP](https://www.ieeesmc.org/bmi/wp-content/uploads/sites/28/2025/11/CFP-IEEE-SMC-2026-BMI.pdf)) |
| IEEE SSCI 2027 / ICASSP 2027 | 10 Sep / 23 Sep 2026 | — | Feb / May 2027 | — | Passed ([ICASSP 2027](https://2027.ieeeicassp.org/important-dates/)) |

The FUZZ-IEEE 2027 page limit is not posted yet. The 2025 edition allowed **6 pages including references**, plus up to 2 extra pages at €125 each, under double-blind review ([FUZZ-IEEE 2025 author instructions](https://fuzzieee2025.conf.lip6.fr/author-instructions/)). WCCI 2026 also counted appendices toward the 6 pages ([WCCI 2026 author info](https://attend.ieee.org/wcci-2026/information-for-authors)). Plan on the same rules for 2027.

Accepted FUZZ-IEEE special sessions were due to be announced around 1 December 2026. UTS, which organises the 2027 conference, has run a recurring Fuzzy Machine Learning special session ([UTS news](https://www.uts.edu.au/news/2025/12/call-for-papers-special-session-on-fuzzy-machine-learning-at-fuzz-ieee2026)). A matching explainable-AI or fuzzy-NLP session would improve reviewer fit. You cannot submit the same paper to both FUZZ-IEEE and IJCNN, and the FUZZ-IEEE notification (1 April) comes after the IJCNN and probably the SMC deadlines. You therefore have to commit to one venue up front. There is no safety net within the same cycle.

I found no official acceptance rates for FUZZ-IEEE. The closest proxy is sister CIS conference CEC, which accepted 53% in 2024 and 38% in 2026 according to a third-party list ([Tanabe EC list](https://ryojitanabe.github.io/ecconf)). The "borderline-to-probable accept" estimate is a reviewer-style judgment, not a measured probability.

## Indian IEEE conferences close sooner but undersell the work

If "soonest deadline" means literally the next IEEE-linked deadline, the open options are Indian and South Asian:

- **INDIACom-2027 (New Delhi, 7–9 April 2027): deadline 7 December 2026.** It is technically approved by the IEEE Delhi Section under **Conference ID 74162**, and papers go to IEEE Xplore subject to IEEE integrity review ([INDIACom](https://bvicam.ac.in/indiacom/)). It is the most credibly verified of the near-term options.
- **IEEE IATMSI-2027 (Kathmandu, hybrid, 20–22 May 2027): deadline 20 December 2026.** Papers are limited to 6 pages ([IATMSI CFP](https://iatmsi.iiitm.ac.in/wp-content/uploads/2026/07/CFP-IATMSI-2027_v1.pdf); [Anushram](https://www.anushram.com/article/upcoming-ieee-conferences-in-india)). Its social-innovation theme suits an access-to-justice framing.
- **IEEE CONECCT 2027 (Bangalore): conflicting dates.** The site lists a **15 December 2026** deadline but also says the call for papers "opens December 2026", for a July 2027 conference ([CONECCT](https://ieee-conecct.org/)). The 15 December date may be a placeholder, so confirm with the organisers.
- **Closed or not yet announced.** The IEEE India Council flagship INDICON 2026 closed in August ([IEEE India Council](https://ieeeindiacouncil.org/ieee-india-council-international-conference-indicon-2026/)), and the Region 10 flagship TENCON 2026 closed in May ([IEEE R10](https://www.ieeer10.org/2026/01/22/call-for-papers-ieee-tencon-2026/)). Neither has a 2027 call yet.
- **Avoid.** ICCCNT 2026 is published by EPiC rather than IEEE and uses a Gmail contact address ([EasyChair CFP](https://easychair.org/cfp/17icccnt2026)). IEEE SANKALP is billed as a "proposed" IEEE conference, and its deadline (30 November) is effectively past.

The work is already above the typical bar for these venues. Submitting there trades reach and prestige for speed, though, and a 7 December deadline leaves no time to fix the length and baseline problems. One trap applies to all of them: an "IEEE" logo proves nothing. Confirm the conference ID on IEEE's conference search and find past proceedings in IEEE Xplore ([AIScholar guide](https://www.aischolar.com/news/article/how-to-check-if-conference-is-ei-indexed)).

## Seven weeks of fixes separate the draft from submission

The draft already uses the IEEEtran conference class and targets FUZZ-IEEE 2027. By rough estimate, though, it runs to **7–8 pages without its appendix**:

- about 2,600 words of body text;
- four full-width and four single-column tables;
- one figure;
- about 30 references.

The appendix sits in the same file and would count toward the limit. Author and code-URL placeholders remain, and the 6-epoch InLegalBERT re-run (69.3% median, still +5.9 points over the fuzzy tree) is not yet in the text ([paper/main.tex](../paper/main.tex); [docs/decisions.md](../docs/decisions.md)).

In priority order, the blockers are:

1. Compile the paper and cut it to 6 pages, or budget for paid extra pages. Move the appendix into a separate supplement and merge the leakage and dominance tables.
2. Anonymise it, using an anonymous repository link.
3. Fold in the 6-epoch InLegalBERT numbers, and drop the "lower bound" wording.
4. Add the published ~76% ILDC_single result to the main table. If possible, also run a hierarchical InLegalBERT. This heads off the weak-baseline critique.
5. Lead the abstract with the fuzzy-vs-crisp AURC result. State precisely that fuzziness ties, rather than beats, other smooth concept models.
6. Add the missing citations listed above.

Several steps would strengthen the paper but are not blockers:

- **A hybrid experiment.** Run fuzzy-membership abstention on top of InLegalBERT, to show that the fuzzy layer adds value to a strong model.
- **A small second-annotator agreement study.** Concept spot-check precision is only 63%.
- **A check of `multi_dev` against test in IL-TUR.** Any overlap there would affect published IL-TUR numbers and greatly strengthen the data contribution.

## Conclusion

The best route is to split the work. The fuzzy-method paper goes to FUZZ-IEEE, where reviewers value linguistic rules, Ruspini partitions and membership-based abstention. The IL-TUR data-integrity findings (dev containing test, corrupted negation, near-duplicates) reach the legal-NLP community more directly as a short non-IEEE note, for example at the ACL NLLP workshop, provided the two papers do not overlap enough to count as dual submission. Keeping the main paper's scope tighter also helps with the 6-page limit.

The deeper risk is not the venue but the concept-dominance finding. If one concept explains 94.5% of the tree's decisions, a sharp reviewer will ask what the fuzzy rule base is really learning. The answer that survives review is to present that collapse openly as a diagnostic of how thin the textual signal in ILDC is, backed by the AURC result. That framing is what carries the paper at FUZZ-IEEE.
