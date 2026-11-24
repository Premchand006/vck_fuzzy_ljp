# User guide: what you have to do, step by step

This guide covers everything that needs a human: decisions, account actions, manual checks and the writing. Everything else is automated. Commands run from `d:\Research\VCK_Legal\vck-fuzzy-ljp` in PowerShell:

```powershell
cd d:\Research\VCK_Legal\vck-fuzzy-ljp
.venv\Scripts\activate          # once per terminal; afterwards "python" means the project venv
```

Legend: 🧑 = only you can do it · 🤖 = a command does it · ⏱ = rough duration (estimates)

---

## Phase 0: one-time setup (already done unless noted)

| # | Step | Status |
|---|---|---|
| 0.1 | Python venv with pinned packages (`env.lock`) | ✅ done |
| 0.2 | Unit tests pass (`python run.py test`) | ✅ 38/38 |
| 0.3 | Hugging Face login on this PC | ✅ a token is present |
| 0.4 | 🧑 **Accept the IL-TUR dataset conditions.** Open https://huggingface.co/datasets/Exploration-Lab/IL-TUR while logged in to the same HF account, and click *Agree and access repository*. Approval is automatic. | ❗ **TO DO**: everything below is blocked until this is done |
| 0.5 | 🧑 (optional) Install LaTeX ([MiKTeX](https://miktex.org/download)) to compile the paper locally. Alternatively, upload `paper/` to Overleaf. | optional |
| 0.6 | 🧑 (optional) `git config user.name/user.email`, then make the first commit (see Phase 4). The repo is `git init`-ed but has no commits. | optional, recommended |

## Phase 1: data (Day 1) · 🤖 ⏱ 5–15 min

```powershell
python run.py data
```
> ✅ **Done on 20 Nov 2026.** Two problems were found and fixed automatically (details in `docs/decisions.md`):
> (1) HF `single_dev` contained the entire test set. It is now reduced to the original 994 dev documents.
> (2) The ILDC text had "co…"/"no…" corruptions ("the companyrt does number sit"); these were reversed for all splits.
> `run.py` always uses `.venv` now, so `python run.py ...` works even without activating the venv.
- Downloads `cjpe/{single_train,single_dev,test,expert}` and preprocesses them.
- 🧑 **Check, and note the findings in `docs/decisions.md` (Run log):**
  - `results/data_stats.csv`: split sizes (U2: is `single_dev` about 994 or about 2.5k docs? Use what loads), %accepted, sentence counts.
  - `results/split_audit.csv`: shared ids/texts between splits (U4: is expert ⊂ test?).
  - `results/sentence_samples.txt`: skim the 10 documents. If sentences are often cut after abbreviations (estimate < 5% is fine), add the abbreviation to `configs/base.yaml → preprocess.abbreviations` and rerun.

## Phase 2: concept pilot and wording (Days 2–3) · 🤖 + 🧑

```powershell
python run.py pilot             # 300 train docs, prints docs/min; writes results/concept_spotcheck.csv
```
- The pilot speed tells you how long the full CPU run will take: (number of docs) ÷ (docs/min). For about 9k docs at, say, 20 docs/min, that is about 7.5 h, which can run overnight. If it is much slower:
  - set `concepts.encoder: BAAI/bge-small-en-v1.5` in `configs/base.yaml` (log the change), **or**
  - run concept scoring on Colab (the notebook has a switch for it).
- 🧑 **Spot-check.** Open `results/concept_spotcheck.csv` in Excel. For each row, put `1` in `relevant` if the evidence sentence really supports the concept, and `0` otherwise. This is the "author-judged precision" reported in the paper.
- 🧑 **Revise concepts if needed** (train/dev evidence only). If a concept's evidence is mostly wrong, edit its `query`/`hypothesis` in `configs/concepts.yaml`, **record the edit in `docs/concept_changelog.md`**, delete `features/pairs/train/`, and rerun the pilot.
  - Never add outcome words ("allowed", "dismissed", "set aside", ...). The validator blocks them.
- 🧑 Read the CLMN paper (arXiv 2510.10063, U5). If it covers trees, abstention or legal data, adjust the novelty wording in `paper/main.tex`, Introduction.

## Phase 3: full features, models, InLegalBERT (Days 4–6)

```powershell
python run.py features          # all splits; resumable: just rerun it if interrupted
python run.py freeze-concepts   # after this, concepts.yaml must not change
python run.py train             # fuzzifiers + diagnostics, FDT grid, baselines
```
- 🧑 Look at `results/concept_diagnostics.csv` (dead concepts, correlation with the label) and `results/concept_corr_flags.csv`.
  - If the FDT's dev macro-F1 (in the printout and in `docs/decisions.md`) is below about 58% accuracy, follow risk #2 in the blueprint: improve concept wording on dev, before freezing.
- **InLegalBERT on Colab** (🧑, ⏱ about 2–3 h of GPU):
  1. `python run.py pack-colab`. This creates `colab_bundle.zip`, which contains no test labels.
  2. Upload it to Google Drive at `MyDrive/vck/colab_bundle.zip`.
  3. Open `notebooks/colab_gpu_stages.ipynb` in Colab (File → Upload notebook), select a T4 GPU, and run all cells.
  4. Download `MyDrive/vck/outputs/inlegalbert/*` into `features\inlegalbert\` on the PC.

## Phase 4: freeze and pre-register (Day 7) · 🧑 critical

```powershell
python run.py select --cv       # R1 (a,b,λ), ablation models, 5x2cv, InLegalBERT median seed, freeze
```
1. Open `docs/preregistration.md` and check that it matches `docs/frozen_config.json`. Fill in the date and the authors A/B/C.
2. Change `STATUS: DRAFT` to `STATUS: COMMITTED`.
3. Commit:
   ```powershell
   git add -A
   git commit -m "Pre-registration and frozen configuration before test evaluation"
   ```
   (`data/`, `features/` and `models/` are git-ignored. The SHA values in `frozen_config.json` pin the models.)

## Phase 5: the single test run (Day 8) · 🤖 ⏱ minutes

```powershell
python run.py eval              # 09 final eval (ONCE) + 10 leakage + 11 alignment
python run.py assets            # tables, figures, numbers.tex, qualitative examples
```
- If 09 refuses to run, it tells you why (preregistration not committed, concepts changed, configs changed).
- **Do not rerun 09 because a result is disappointing.** A rerun is only for a bug: `python scripts/09_final_eval.py --force "bug: <what>"`. The reason is logged and must be disclosed.
- 🧑 Open `results/alignment_expert_fields.txt` (U3: the expert annotation format). If the expert fields were not parsed into sentences properly, fix `src/eval/alignment.py::_collect_strings` and rerun **11 only**. Alignment does not touch the main results.

## Phase 6: writing (Days 9–14) · 🧑

- `paper/main.tex` is an IEEEtran draft. Method, setup, limitations and ethics are written; red `\TODO{}` marks result-dependent text.
- **Use only the macros in `paper/numbers.tex`** (for example `\AccFDT`, `\HypHOnediff`, `\HypHThreepholm`) and the generated tables. Never type a number by hand.
- Compile with `python run.py paper` (needs MiKTeX), or on Overleaf (upload `paper/` and `figures/`).
- 🧑 **Day-13 number audit.** For every number in the PDF, write (CSV file, row, column) in a sheet. The comments in `numbers.tex` give the source of each macro.
- 🧑 **Reference check.** Open every DOI/URL in `paper/refs.bib`. Entries marked `VERIFY` must be confirmed (U9).
- 🧑 Do not state the "9 features" detail of Mukhopadhyay et al. unless you read it in the full paper (U10).
- 🧑 Never claim: "first abstention for LJP", "first fuzzy concept bottleneck", "state of the art", "forecasting", or "validated by legal experts".

## Decisions still open (§19.9)

| Decision | Status |
|---|---|
| R1 typed abstention | ✅ approved |
| R2 concept-group leakage audit | ✅ approved |
| Venue | ✅ FUZZ-IEEE 2027. 🧑 **Confirm the deadline and page limit on the official call.** |
| Author roles A/B/C | 🧑 assign them (they are recorded in the preregistration) |
| CLMN full read (U5) | 🧑 Day 1–2 |

## If something goes wrong

| Symptom | What to do |
|---|---|
| `ACCESS DENIED` in `python run.py data` | Do step 0.4 |
| All concept scores near 0.5 | The NLI label order is wrong. The scorer prints a sanity value at start-up, which must be > 0.5. |
| FDT stuck at 1 leaf | Check `results/concept_diagnostics.csv`; the concepts are probably uninformative |
| InLegalBERT ≈ 50% | Check the Colab log. `truncation_side` must be `left` (configs/inlegalbert.yaml). |
| The process stopped mid-way through `features` | Rerun the same command; finished chunks are skipped |
| You want to try something without touching real results | `python run.py smoke` writes everything under `smoke/` |
