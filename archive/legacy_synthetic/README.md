# SYNTHETIC — NEVER USE FOR REPORTED RESULTS

The old project (`d:\Research\VCK_Legal\Project`) contains:
- MATLAB code;
- the 144-case `Delhi_SC_CaseData.csv`, which is generated data, not real cases;
- `copyright_cases_dataset.csv`, which is 6 real cases duplicated about 50 times;
- `legal_cases_extended.xlsx`, which adds 1,000 generated rows;
- the synthetic data generators.

See `Project/AUDIT_REPORT.md` for details.

None of these files were copied into this repository, on purpose. They stay where they are, for the record only. No script here reads them, and no number from them may appear in the paper.

The one reused *idea* is FCM fuzzification with FPC-based selection of the number of terms. It is reimplemented in Python in `src/fuzzy/fuzzifier.py` (`method="fcm"`, `T="auto"`) and used for ablation A1 and for baseline B8.
