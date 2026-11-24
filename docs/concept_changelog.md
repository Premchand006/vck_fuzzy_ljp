# Concept inventory changelog

Rules (spec §7.3):
- Edit `configs/concepts.yaml` only on the basis of **train/dev** diagnostics: the pilot spot-check (`results/concept_spotcheck.csv`), `results/concept_diagnostics.csv` and `results/concept_corr_flags.csv`.
- Record every edit below. Each record gives the date, the concept, the old text, the new text, and the diagnostic that motivated it.
- Freeze before the test run with `python run.py freeze-concepts` (writes `docs/concepts.sha256`). The test `tests/test_concepts_yaml.py` fails if the file changes afterwards.

## v0 (20 Nov 2026)
- The 16 concepts and NLI hypotheses come verbatim from the blueprint, §7.3.
- **Retrieval queries** (`query`) were written for v0 as declarative sentences in court style. The hypotheses are statements *about* the case, whereas the queries resemble what a judgment *says*, so that the bi-encoder retrieves on-topic sentences.
- No edits yet.
