# FUZZ-IEEE 2027: acceptance bar and fit of the paper

Research date: 2026-12-01. Builds on `reports/IEEE conference fit and deadlines.md` (not redone). Anything I could not confirm from a primary source is marked **[unverified]**.

## Takeaway

- **Topic fit is good, contribution-type fit is the weak spot.** The 2027 CFP names "fuzzy systems in social sciences and natural language processing", "fuzzy information extraction, retrieval, fusion, and text mining", "fuzzy data analysis, clustering, classifiers", "uncertainty quantification in machine learning" and "trustworthy machine learning under uncertainty". The paper is in scope. But FUZZ-IEEE papers I sampled are overwhelmingly new methods, new theory or applications; an "audited study" whose main finding is that one concept carries the signal and typed abstention adds nothing is an unusual contribution type there.
- **The venue has almost no precedent for this paper's neighbourhood.** In OpenAlex's FUZZ-IEEE records for 2022-2026 (about 690 works, coverage may be partial) there are 0 hits for "concept bottleneck", 0 for "abstention", 0 for "selective prediction", 0 for "court", and only one legal-text paper (Epting et al. 2024, case-law retrieval). Fuzzy reject options exist but are from one group (Nojima/Ishibuchi lineage), on tabular data. This cuts both ways: novel angle, but no established reviewer pool for it.
- **Best special-session home:** SS10 "Fuzzy machine learning" (UTS/Pedrycz; scope lists "fuzzy neural networks, SVMs, and decision trees" and "interpretability and robustness") or SS07 "Fuzzy Foundation Models: Reasoning, Uncertainty, and Trustworthy AI" (Andreu-Perez, Reformat; scope lists hybrid fuzzy/LLM architectures, retrieval, uncertainty and evidence, explainability, evaluation). No session targets law/LJP; SS13 "Law, Policy and Regulation" is about regulating AI and neurotechnology, not predictive models, so it is a poor match.
- **Hard format rules matter:** 6 pages including references **and appendices**; template deviations "may result in desk rejection"; double-anonymous. The compiled `fuzz2027_overleaf.pdf` is 7 pages (pypdf page count), so it is one page over before any appendix is added.
- **Safety nets exist:** a Companion Proceedings track (3-page invited short papers for high-scoring rejected submissions) and a Conference-to-Journal route to IEEE TFS.
- **Top rejection risks (fuzzy-reviewer view):** (1) fuzziness looks incidental (7 rules over 2 concepts, one concept dominates, fuzzy only wins against its own crisp ablation); (2) contribution is a diagnostic/audit with null results and no new method or theory, plus a trailing accuracy gap and missing recent fuzzy-tree literature; (3) the fuzzy component is thin and unmeasured as interpretability (fixed Ruspini partitions, no fuzzy-community interpretability metrics, no expert validation). Format overrun is a fourth, avoidable risk.

---

## 1. Official FUZZ-IEEE 2027 facts

Source for everything in this section: https://attend.ieee.org/fuzz-2027/ and its subpages, fetched 2026-12-01 through a page-summarising tool (so quotes are the tool's rendering of the pages, not raw HTML).

### Dates (home page lists dates above labels, so mapping was cross-checked)
| Milestone | Date | Cross-check |
|---|---|---|
| Special session / workshop / tutorial proposals | 1 Nov 2026, extended to 15 Nov 2026 | https://attend.ieee.org/fuzz-2027/call-for-proposals/ |
| Special session acceptance notification | 1 Dec 2026 | home page; 17 sessions are now listed |
| **Full paper submission** | **15 Jan 2027** | consistent with earlier report |
| Full paper notification | 1 Apr 2027 | companion page says short-paper invitations go out 2 Apr 2027, consistent |
| Camera-ready | 1 May 2027 | home page |
| Conference | 10-13 Jul 2027, Sydney (UTS organiser; venue "TBA") | home page |

### Author instructions (https://attend.ieee.org/fuzz-2027/initial-author-instructions/)
- "Up to 6 pages, including references and appendices"; up to two extra pages (8 total) for an additional charge (the 2027 fee is not stated on the page **[unverified]**; the 2025 fee was EUR 125/page, https://fuzzieee2025.conf.lip6.fr/author-instructions/).
- IEEE conference proceedings template, 10 pt, PDF. Changes to spacing, font size or other template settings "may result in desk rejection without further review."
- Double-anonymous review; LaTeX author line must be `\author{\IEEEauthorblockN{Anonymous Authors}}`; refer to your own prior work in the third person. Submission via EasyChair; for special-session papers select the session title under the research-topics list.
- Original work only, not under review elsewhere; chairs may share submission lists with other conferences and use plagiarism software.
- AI-generated text must be disclosed in the acknowledgements and the AI system cited in sections that use it.
- The page lists no review criteria.

### Call for papers topics most relevant (home page, #cfp)
Fuzzy machine learning; fuzzy data analysis, clustering, classifiers, pattern recognition; fuzzy information extraction, retrieval, fusion, and text mining; fuzzy systems in social sciences and natural language processing; trustworthy machine learning under uncertainty; reasoning under uncertainty; uncertainty quantification in machine learning and AI; safe and reliable AI in real-world settings; explainable AI in non-stationary environments (only partly relevant).

### Fallback routes
- **Companion Proceedings (new for 2027)**, https://attend.ieee.org/fuzz-2027/companion-proceedings/: invitation only, for submissions "with high review scores and positive reviewer feedback that were not accepted as full papers"; short paper at most 3 pages, must respond to the original reviews; one extra review; invitations 2 Apr, deadline 16 Apr, notification 25 Apr, camera-ready 5 May 2027; published as "2027 IEEE International Conference on Fuzzy Systems Companion". A non-archival poster is offered if the short paper is not accepted.
- **Conference-to-Journal**, https://attend.ieee.org/fuzz-2027/conference-to-journal/: selected papers may be invited (within four weeks after notification) to submit an extended version to IEEE Transactions on Fuzzy Systems, treated as "Revision-to-first review"; no guarantee.

### Special sessions (17 listed) - https://attend.ieee.org/fuzz-2027/special-sessions/
The page gives no session-specific CFP links, contact emails, or submission deadlines/codes **[unverified: special-session paper deadline appears to be the same 15 Jan; not stated]**. Papers in special sessions get the same peer review as regular papers (home page).

Most relevant to this paper:

| ID | Title | Organisers | Description / scope (from the page) | Relevance |
|---|---|---|---|---|
| SS10 | **Fuzzy machine learning** | Keqiuyin Li, Hua Zuo, Guangquan Zhang, Jie Lu (AAII, UTS); Witold Pedrycz (Univ. of Alberta) | Forum for integrating fuzzy techniques with ML for uncertainty, interpretability, robustness. Scope: fuzzy rule-based knowledge representation; fuzzy classification, regression, clustering; fuzzy neural networks, SVMs, and decision trees; interpretability and robustness; information fusion; decision support. | Best match for the fuzzy decision tree. Same UTS group runs workshop WO1 "Fuzzy Machine Learning: Fuzzy Techniques in the New AI Era" (Zuo, Lu), which mentions explainability and uncertainty but not NLP, law or abstention (https://attend.ieee.org/fuzz-2027/workshops/). |
| SS07 | **Fuzzy Foundation Models: Reasoning, Uncertainty, and Trustworthy AI** | Javier Andreu-Perez (Essex); Marek Reformat (Alberta) | Foundation models (LLMs, VLMs) combined with fuzzy representations/reasoning. Scope: hybrid fuzzy/LLM architectures; fuzzy knowledge grounding and retrieval-augmented generation; uncertainty and evidence; explainability; evaluation and benchmarking. | Best match for the retrieve-then-NLI concept scorer plus fuzzy head. Andreu-Perez co-authored the 2026 "Fast Interpretable Fuzzy Tree Learner" and 2024 "Interpreting Contrastive Embeddings ... with Fuzzy Rules" (text), so likely reviewers know exactly this niche. |
| SS09 | **FURAI 2027: Fuzzy and Uncertainty-Aware Methods for Reliable Agentic AI** | Tejas Pravinbhai Patel (Amazon); Ram Hibane (Western Digital); Somesh Rahul (Walmart) | Runtime reliability of agentic AI incl. "act/ask/abstain decision making", uncertainty quantification, explainable justifications. | Abstention keyword only; scope is agentic/tool-using systems. Weak. |
| SS02 | Complex Data Modeling and Trustworthy Reasoning | Dexian Wang (Chengdu UTCM); En Yu (UTS); Ji Xu (Guizhou) | Heterogeneous/uncertain data; "interpretable and trustworthy fuzzy systems", "uncertainty quantification", clustering and classification. | Generic, possible. |
| SS11 | Generalized Aggregation Functions and Information Fusion under Uncertainty (INFUS) | Dimuro, Bustince, Fernandez, Lucca, Asmus, Marco-Detchart, Dalmazo | Aggregation operators, Choquet/Sugeno integrals; explainable/interpretable systems. | Weak (paper's aggregation is Gini-based tree, not integrals). |
| SS13 | Law, Policy and Regulation on Intelligent Systems: From Fuzzy Logic to Neurotechnology | Raphaella Revis, Avinash Singh (UTS) | Legal/policy frameworks for AI, neurotech, wearables; accountability, explainability, EU AI Act, GDPR. | Name-matches "law" but is about regulation, not legal NLP or prediction. A mismatched reviewer pool is a risk. |
| SS16 | Responsible and Agentic Intelligent Decision-Making: Explainability, Trustworthiness, and Agentic Architectures | Rosa M. Rodriguez, Bapi Dutta, Luis Martinez (Jaen) | Explainable, fair, trustworthy decision support, group decisions. | Weak. |

The remaining sessions (real-world fuzzy/possibility applications, energy and climate, healthcare multimodal, two federated-learning sessions, self-organising clustering, trustworthy AI for wellbeing/science, fuzzy control, fuzzy knowledge-base transformation, renewable energy) are not relevant. **There is no special session on fuzzy NLP/text, explainable fuzzy AI per se, or legal prediction.** Choosing the regular track versus SS10/SS07 is a judgment call; a special-session label tends to route the paper to organiser-selected reviewers (practice, not documented on the site **[unverified]**).

---

## 2. What FUZZ-IEEE accepts in this area: representative papers

Method: I took the proceedings tables of contents (FUZZ 2025: https://www.proceedings.com/content/082/082263webtoc.pdf, FUZZ-IEEE 2024: https://www.proceedings.com/content/075/075665webtoc.pdf) and queried OpenAlex (source "IEEE International Conference on Fuzzy Systems (FUZZ-IEEE)", https://api.openalex.org/sources/S4210187232) by title and abstract for 2022-2026, then read abstracts via OpenAlex. Abstract text is OpenAlex's copy of the IEEE abstract. Neither the TOCs nor OpenAlex are guaranteed complete (OpenAlex count of FUZZ-IEEE works per year: 2022 157, 2023 138, 2024 116, 2025 178, 2026 100). I did not find official acceptance rates **[unverified]**.

### Fuzzy decision trees / fuzzy rule-based classifiers / explainable fuzzy systems
| Year | Paper | Contribution type | What it does | Link |
|---|---|---|---|---|
| 2026 (WCCI) | A Fast Interpretable Fuzzy Tree Learner (Fumanal-Idocin, Fernandez-Peralta, Andreu-Perez) | **New algorithm** | Adapts crisp greedy tree splitting to fuzzy trees; comparable accuracy to state-of-the-art fuzzy classifiers at far lower cost than evolutionary methods, small rule bases. Tabular benchmarks. | https://doi.org/10.1109/fuzz69877.2026.11626424 ; https://arxiv.org/abs/2512.11616 |
| 2025 | An Explainable Brain Tumor Classification System based on Fuzzy Decision Trees (Ducange, Fazzolari, Marcelloni, Miglionico) | **Application + comparison** | Compares types of fuzzy decision trees as inherently interpretable alternative to post-hoc XAI for MRI tumour classification. | https://doi.org/10.1109/fuzz62266.2025.11152123 |
| 2025 | Exploiting Fuzzy Regression Trees for M&A Sustainability Prediction (Ducange, Marcelloni, Miglionico, Pistolesi) | **Application** | Multiway fuzzy regression trees on ~1,000 deals; studies complexity versus performance trade-off. Closest in spirit (multiway fuzzy tree, high-stakes domain, interpretability framing). | https://doi.org/10.1109/fuzz62266.2025.11197605 |
| 2024 | A User Study on the Utility of Context-Aware Explanations ... Error Analysis of Fuzzy Decision Trees (Fernandez, Gomez, Puerta, Aledo) | **New method + human evaluation** | Context-enriched local explanations for fuzzy decision trees, validated with 26 participants. Shows interpretability can be measured by a user study. | https://doi.org/10.1109/fuzz-ieee60900.2024.10611812 |
| 2025 | Crisp Complexity of Fuzzy Classifiers (Fernandez-Peralta, Fumanal-Idocin, Andreu-Perez) | **Methodology / analysis** | Reduces fuzzy rule-based classifiers to equivalent crisp ones and defines a complexity metric; argues fuzzy classifiers lack traction outside fuzzy venues. Directly relevant to the paper's fuzzy-vs-crisp ablation. | https://doi.org/10.1109/fuzz62266.2025.11197604 |
| 2025 | FAME: Fuzzy Additive Models for Explainable AI (Gokmen, Guven, Kumbasar) | **New model** | Additive index model of single-input fuzzy systems; interpretable with small accuracy loss. | https://arxiv.org/abs/2504.07011 |
| 2025 | Assessing the Interpretability of Fuzzy Rule Bases | **Methodology** (title only; abstract not retrieved) | Interpretability assessment of rule bases; shows the community has measures. | https://doi.org/10.1109/fuzz62266.2025.11152209 |

### Reject option / set-valued / uncertainty
| Year | Paper | Type | What it does | Link |
|---|---|---|---|---|
| 2023 | Fuzzy Classifiers with a Two-Stage Reject Option (Nojima, Kawano, Shimahara, ...) | **New algorithm** | Threshold-based reject, then a second ML model confirms or overrides; accuracy-rejection trade-off. Cited in the draft. | https://doi.org/10.1109/fuzz52849.2023.10309729 |
| 2024 | Hierarchical Fuzzy Classifier Design Using a Reject Option (Fuerst, Masuyama, Nojima) | **New algorithm** | Cheap few-feature fuzzy classifier answers most inputs, accurate one handles boundary cases; two datasets. | https://doi.org/10.1109/fuzz-ieee60900.2024.10612164 |
| 2025 | Reliable Classification with Conformal Learning and Interval-Type 2 Fuzzy Sets (Fumanal-Idocin, Andreu-Perez) | **Method + discussion** | Conformal prediction on fuzzy rule-based classifiers; argues IT2 sets improve output quality over type-1 and crisp rules. Direct competitor framing for "uncertainty beyond a margin score". | https://doi.org/10.1109/fuzz62266.2025.11197603 |
| 2025 | Convex Mixture Criterion Based Evidential Set-Valued Classification (Imoussaten) | **Theory/method** | Cautious set-valued classifier within belief functions. | https://doi.org/10.1109/fuzz62266.2025.11152101 |

### Fuzzy + NLP / transformers / LLMs
| Year | Paper | Type | What it does | Link |
|---|---|---|---|---|
| 2024 | Interpreting Contrastive Embeddings in Specific Domains with Fuzzy Rules (Fumanal-Idocin, Jamalifard, Andreu-Perez) | **Method + application** | Fuzzy rule-based classifier over text features mapped into CLIP space, clinical reports and film reviews; discusses rules and feature importance. Closest text precedent; mentions "legal procedures" as motivation. | https://doi.org/10.1109/fuzz-ieee60900.2024.10611816 |
| 2025 | Generating Trustworthy Explanations with a Language Model Enriched by Fuzzy Rule-Based Systems (Perez-Ferreiro, Catala, Bugarin-Diz, Alonso-Moral) | **Architecture + user-facing evaluation** | Fuzzy rule base grounds LLM verbalisations; reduces hallucination (Wilcoxon tests), medical domain. | https://doi.org/10.1109/fuzz62266.2025.11152139 |
| 2023 | Fuzzy Fingerprinting Transformer Language-Models for Emotion Recognition in Conversations (Pereira, Ribeiro, Moniz, Coheur) | **Method** | RoBERTa embeddings fed to an interpretable fuzzy-fingerprint classifier; near state of the art with a lighter model on DailyDialog. | https://doi.org/10.1109/fuzz52849.2023.10309719 |
| 2024 | Leveraging Fuzzy Fingerprints from LLMs for Authorship Attribution (Ribeiro, Carvalho, Coheur) | **Method** | New fuzzy-fingerprint use with LLMs, state-of-the-art results on two datasets. | https://doi.org/10.1109/fuzz-ieee60900.2024.10612177 |
| 2026 (WCCI) | Interval-Valued Epistemic Reasoning for Hallucination-Aware Language Models (Seth, Muhuri) | **New method** | Type-2 fuzzy inference over token entropy and logit margin, TruthfulQA; claims to beat entropy/scalar-uncertainty baselines. | https://doi.org/10.1109/fuzz69877.2026.11626347 |
| 2025 | Fuzzy Confidence Attention: Token-Level Uncertainty for Robust Transformer Models (Seth, Muhuri) | **New method** (title only) | Fuzzy uncertainty in transformer attention. | https://doi.org/10.1109/fuzz62266.2025.11152151 |

### Legal / law
| Year | Paper | Type | What it does | Link |
|---|---|---|---|---|
| 2024 | Ranking Case Law by Context Dimensions Using Fuzzy Fingerprints (Epting, Almeida, Carvalho) | **Method + application** | Retrieval of workplace-discrimination case law (HUDOC, BAILII, EUR-LEX) combining semantic, lexical and context-dimension signals; interpretability emphasis. The only legal-text paper I found in 2022-2026. | https://doi.org/10.1109/fuzz-ieee60900.2024.10612086 ; https://cris.maastrichtuniversity.nl/en/publications/ranking-case-law-by-context-dimensions-using-fuzzy-fingerprints/ |
| 2025 | Using Quantum Fuzzy Inference Engine for Crime Prediction (Acampora et al.) | **Application/novel hardware angle** | Quantum fuzzy rule-based system for crime rates; marginally better RMSE than classical. Not legal text. | https://doi.org/10.1109/fuzz62266.2025.11152071 |
| 1998 | Fuzzy case-based reasoning for legal inference (Hirota, Yoshino et al.) | Application | Historical precedent at the predecessor conference (as reported by search; not independently re-verified). | **[unverified]** |

### Pattern read from the sample
1. **Most papers propose something**: an algorithm (Fast Fuzzy Tree Learner, FAME, two-stage reject), a framework (conformal + IT2), or an application with a fuzzy model as the interpretable component (Ducange/Marcelloni trees). Diagnostic or audit papers are rare in what I sampled; "Crisp Complexity of Fuzzy Classifiers" and the user study are the nearest.
2. **Accuracy parity with non-fuzzy models is usually enough** when the story is interpretability (FAME: "marginal reduction in accuracy"; fuzzy fingerprint: lighter model near state of the art; fuzzy tree learner: "comparable"). An accuracy gap of 5-6 points to a fine-tuned transformer is not unusual to report there, but reviewers expect a stated interpretability benefit that is measured.
3. **Interpretability is often measured** (rule count, interpretability indices, user study, complexity metrics); the paper reports rule count and length and a trace to supporting sentences but no human or index-based interpretability evaluation (checked `paper/main.tex` line 192: "rule count and length").
4. **Fuzzy-literature framing is dense**: citing the Ducange/Marcelloni multiway fuzzy tree line, Fumanal-Idocin/Andreu-Perez work, and Nojima reject options is the norm. `paper/refs.bib` currently has Nojima (2016, 2023), Yuan, Janikow, `fuzzytree`, CLMN, but no Ducange/Marcelloni, Fumanal-Idocin, Epting, or Crisp Complexity entries (grep of refs.bib returned only the two Nojima entries for those names).

---

## 3. Review criteria and what fuzzy reviewers criticise

### What is officially public
- **No FUZZ-IEEE 2027 review form or criteria are published.** The author-instructions page lists none (above). FUZZ-IEEE 2025's author page also lists none: it mentions only IEEE CrossCheck screening and that the programme committee may reject even accepted papers (https://fuzzieee2025.conf.lip6.fr/author-instructions/). WCCI 2026's author page states double-blind review and desk rejection for plagiarism or formatting violations but no scoring criteria (https://attend.ieee.org/wcci-2026/information-for-authors). The WCCI 2022 reviewer-guidelines page (https://wcci2022.org/reviewer-guidelines/) was blocked by Cloudflare for me; a search snippet says reviewers must "discuss the strengths and weaknesses of each paper and address all the explicit criteria provided in the review form", but I could not read the criteria **[unverified: the standard originality / technical quality / relevance / presentation list is typical of IEEE conference forms but I did not find FUZZ-IEEE's actual form]**.
- **The one primary document that states what the fuzzy community asks reviewers to check** is the IFSA Council's "Recommendations ... on fuzzy-related publications", approved in principle 8 June 2026 and drawn from advice by Bernard De Baets (Editor-in-Chief of Fuzzy Sets and Systems): https://fuzzysystems.org/doc/IFSA_recomend.pdf. It recommends that conferences put these in their calls and reviewer instructions (section 4). Key points (verbatim quotes):
  - Structure: practical problem; current methods and their limitations; the new idea and how it overcomes them.
  - "Some authors do not even bother to google what is already known. So, when a reviewer places the paper title in the google search, immediately several papers not cited by the authors pop up."
  - "Some new authors naively think that novelty is enough for publication, but if a new method is worse that what is used now - who needs it?"
  - "Some authors do compare their new method with what is known now, but they only compare with other fuzzy methods - while there is no attempt to compare with other techniques for solving the same problem."
  - "Some authors only compare with what many practitioners use, but they also need to compare with what has been proposed in published papers."
  - The comparison "does not have to be 100% convincing", but the criterion of "better" (accuracy, time, ease of understanding, "better match of results with common sense") must be explicit.
  - It warns of "negative attitude about fuzzy" when papers give a new definition or method and a numerical example "without any justification of why the proposed method is better than what was done before."
  - Reproducibility is expected "as much ... as possible."
  This is not a FUZZ-IEEE rule, but it is the community's current stated norm, and FUZZ-IEEE 2027 reviewers are drawn from it.
- IEEE TFS scope (secondary listings only, dated): "theory, design or an application of fuzzy systems", with emphasis on engineering applications **[unverified: only secondary mirrors found]**. This is relevant to the C2J route.

### Typical fuzzy-reviewer criticisms (my synthesis; the IFSA text supports the first two, the rest are inferences from the conference sample and the IFSA text, not from any quoted review form **[unverified]**)
1. "Why fuzzy?" / fuzziness is incidental: does the fuzzy component change results versus a crisp or smooth non-fuzzy equivalent?
2. Missing comparison with non-fuzzy methods for the same task, and with published fuzzy methods (not only popular tools).
3. Missing recent fuzzy literature.
4. Interpretability asserted but not measured.
5. Novelty: a numerical result without a clear new idea.
6. Anonymity/format violations.

---

## 4. Verdict and risks

### Fit
**Yes, it fits the topics** (fuzzy NLP and social-science applications; fuzzy classifiers/decision trees; uncertainty quantification; interpretable and trustworthy ML). **Fit as to contribution type is borderline.** The strongest assets in fuzzy-reviewer terms are: public benchmark, pre-registration and Holm-corrected tests (rare in the fuzzy literature I sampled), a fuzzy-vs-crisp ablation that isolates the fuzzy contribution (AURC +0.047 worse for crisp [+0.029, +0.065]), fuzzy baselines already in the draft (binary-split fuzzy tree, ANFIS, keyword-input fuzzy tree), and a rare honest diagnosis. I put it at borderline for a full paper; the Companion Proceedings track and special-session routing are real fallbacks. This is a judgment, not a measured probability.

### Top rejection risks from a fuzzy-systems reviewer's perspective
1. **"Fuzziness is incidental" / the model collapses to one concept.** 7 rules over 2 concepts; the tree agrees with a single C13 threshold on 94.5% of cases and C13 alone gives 63.3% accuracy (figures from the earlier report). The only fuzzy win is relative to the paper's own crisp tree on AURC; sparse LR and HistGradBoost reach the same AURC (0.283), so a reviewer can say "a smooth non-fuzzy score does the same." The fuzzy layer is also the last stage; the heavy lifting is by a frozen retrieve-then-NLI scorer that is not fuzzy. Mitigation: lead with fuzzy-vs-crisp, state precisely that fuzziness ties other smooth models, and cite/contrast with *Crisp Complexity of Fuzzy Classifiers* (FUZZ 2025).
2. **Contribution type and gaps against the published fuzzy literature.** No new algorithm or theory (Proposition 1 is partition of unity; Proposition 2 is elementary), typed abstention is null by construction, accuracy trails InLegalBERT (68.6-69.3%) and published ILDC results (about 76%), and the related-work section omits the venue's own recent work: Ducange/Marcelloni multiway fuzzy trees (FUZZ 2025), the Fast Interpretable Fuzzy Tree Learner (FUZZ 2026), conformal + IT2 reliability (FUZZ 2025), and fuzzy text/legal precedents (Fumanal-Idocin 2024, Epting 2024). Per the IFSA text, "papers ... where reviewer googles the title and finds uncited papers" is a named failure mode. Mitigation: add these citations and, ideally, run the Fast Fuzzy Tree Learner or a Ducange-style FDT as a fuzzy-community baseline (the draft's `fuzzytree` binary-split tree may be seen as a weak fuzzy baseline).
3. **Interpretability and the fuzzy design are not evaluated on the community's terms.** Ruspini Low/Med/High partitions are fixed, not learned or expert-validated; no interpretability index, complexity metric or user study (the 2024 user-study paper and the 2025 interpretability-assessment paper set the precedent); concept spot-check precision is only 63% (earlier report), which undercuts "reads supporting sentences". Mitigation: report an interpretability measure and the concept-C13 provenance honestly, with the concept-dominance finding framed as a diagnostic.
4. **Procedural (avoidable):** the compiled PDF is 7 pages against a 6-page limit that includes references and appendices; template deviations risk desk rejection; keep the anonymous repo link; disclose AI-generated text in the acknowledgements if any.

---

## 5. Implications for the paper

1. **Frame for the fuzzy audience:** open with "what does the fuzzy layer buy?" and put the fuzzy-vs-crisp AURC result and the concept-dominance finding up front as an empirical answer to the "why fuzzy" question the IFSA recommendations tell reviewers to ask. Do not claim superiority over smooth non-fuzzy scorers.
2. **Cite the venue's recent work:** Ducange et al. FUZZ 2025 (multiway fuzzy trees), Fumanal-Idocin et al. FUZZ 2026 and FUZZ 2025 (fast fuzzy tree; conformal + IT2; crisp complexity; text rules), Epting et al. FUZZ 2024 (legal case-law fuzzy fingerprints), Nojima et al. 2023 and Fuerst et al. 2024 (reject option). DOIs are in section 2. This also reduces the "reinventing the wheel" criticism.
3. **Add at least one published fuzzy baseline** beyond the existing fuzzytree/ANFIS if time allows (the open-source code of the Fast Fuzzy Tree Learner is linked from https://arxiv.org/abs/2512.11616).
4. **Add a measured interpretability item:** rule count/length are already reported; add a complexity/interpretability index or a small faithfulness/user check. Treat the 63% concept precision as a limitation, not a footnote.
5. **Trim to 6 pages or budget the extra page:** the compiled PDF is 7 pages; the extra-page fee for 2027 is not yet stated **[unverified]**; the limit covers appendices, so move the reproducibility details to the anonymous repo.
6. **Choose the submission track deliberately:** SS07 (fuzzy + foundation models/retrieval/evaluation) or SS10 (fuzzy machine learning, explicitly lists fuzzy decision trees and interpretability) are the plausible special sessions; otherwise the regular track under the "fuzzy systems in social sciences and NLP" topic. Do not submit under SS13 (regulation of AI) or SS09 (agentic AI). Contact the special-session organisers (the page lists no emails; use fuzz.ieee2027@gmail.com **[the conference's academic enquiries address from the home page]**) to confirm the special-session deadline equals 15 Jan.
7. **Know the fallbacks:** if rejected with strong scores, a 3-page Companion short paper (invitations 2 Apr 2027, deadline 16 Apr) is possible; a very strong accepted paper could be invited to TFS. Dual submission to IJCNN (deadline 31 Jan) is not allowed in parallel with FUZZ-IEEE.
