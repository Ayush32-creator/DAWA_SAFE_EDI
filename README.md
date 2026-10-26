# DawaSafe

*A machine learning system for detecting look-alike/sound-alike (LASA) medicine brand names in India.*

EDI project, CSE (AI & ML), Vishwakarma Institute of Technology, Pune. See `CLAUDE.md` for the full project plan.

> Decision support and research only, not medical advice. Always confirm with your doctor or pharmacist.

DawaSafe audits the Indian brand catalogue for confusable names that contain different drugs (ranked by
danger), checks printed prescriptions for look-alike medicines (OCR), and screens proposed brand names
against existing ones.

## Project status

| Phase | Status | Tag | Summary |
|---|---|---|---|
| 1. Data and ground truth | done | `phase-1` | `results/phase1_ground_truth_report.md` |
| 2. Cleaning and candidate pairs | done | `phase-2` | `results/phase2_cleaning_summary.md`, `results/phase2_blocking_report.md` |
| 3. Similarity features | done | `phase-3`, `phase-3-review` | `results/phase3_features_summary.md` |
| 4. Model, danger scoring, market audit | done (model frozen) | `phase-4` | `results/rq2_revision_report.md`, `results/audit_report.md` |
| 5. Prescription pipeline (synthetic) | done (no strip check) | `phase-5` | `results/phase5_summary.md` |
| 6. Validation | done: single-rater pharmacist study; real printed prescriptions (39, plus a fresh set of 16) | – | `results/phase6/` |
| 7. Streamlit app | done, revised | `phase-7`, `phase-7.1` | `results/phase7_summary.md`, `results/app_revision_summary.md` |
| 8. Paper material | done (final reproducibility run 2026-10-27; handwritten prescriptions cancelled, future work) | `phase-8` | `results/paper/README.md` |

## Quick start: run the app locally

You need the processed data (`data/processed/`, produced by Phases 1–5) and the frozen model (`models/`).
Neither is in Git: ask the team for a copy, or rebuild them with the phase scripts below.

```bash
python -m venv .venv
.venv/Scripts/activate                 # Windows; use `source .venv/bin/activate` on Linux/macOS
pip install -r requirements.txt
pip install -e .
python scripts/phase7_export_app_data.py   # writes app/artifacts/ (~16 MB, derived files only)
streamlit run app/streamlit_app.py         # from the repo root, so .streamlit/config.toml is used
```

The app opens at http://localhost:8501 and works offline (the Inter font is bundled). To read photos,
install Tesseract (fast) and, optionally, the PaddleOCR environment (most accurate); see below. Without
an OCR engine you can still type brand names.

On low-memory Windows machines (about 6 GB RAM), set `OPENBLAS_NUM_THREADS=1` if NumPy reports an OpenBLAS
memory-allocation error, and do not run the app while a heavy phase script is running.

## Setup

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows; use `source .venv/bin/activate` on Linux/macOS
pip install -r requirements.txt   # pinned versions used for the results (Python 3.14.6)
pip install -e .
```

### PaddleOCR environment (Python 3.12, optional but recommended)

PaddlePaddle has no build for the main environment's Python (3.14), so PaddleOCR, the most accurate
OCR engine in Phase 5, lives in a second virtual environment. The app and the Phase 5 scripts call
it as a separate process.

```bash
py -3.12 -m venv .venv-paddle            # Windows; any Python 3.12 works
.venv-paddle/Scripts/python -m pip install paddlepaddle==3.3.1 paddleocr==3.7.0
```

Tested with paddlepaddle 3.3.1, paddleocr 3.7.0 (paddlex 3.7.2), PP-OCRv5 mobile models (downloaded on
first use), CPU only, MKL-DNN off. Without this environment, the app uses Tesseract.

Tesseract (fast fallback): install Tesseract 5 (Windows installer from UB Mannheim, or
`apt install tesseract-ocr` on Linux); the default Windows path `C:\Program Files\Tesseract-OCR` is found
automatically.

### Raw data

Raw data is **not** in the repository (licensing). Place these files in `data/raw/` (never modified by the code):

| File | Source |
|---|---|
| `A_Z_medicines_dataset_of_India.csv` | Kaggle: A-Z Medicine Dataset of India (Shudhanshu Singh) |
| `medicine_dataset.csv` | Kaggle: 250k Medicines Usage, Side Effects and Substitutes (Shudhanshu Singh) |
| `indian_medicine_data_mohneesh7.csv` | Kaggle: Indian Medicine Data (mohneesh7), file `medicine_data.csv` renamed |
| `ISMP_ConfusedDrugNames_NEW.pdf` | ISMP List of Confused Drug Names |
| `ISMP_HighAlert_AcuteCare_List_NEW.pdf` | ISMP High-Alert Medications in Acute Care Settings |
| `LASA_ground_truth_pairs_new.xlsx` | Team-compiled Indian LASA ground truth |

## Running each phase

| Phase | Command |
|---|---|
| 1. Data preparation | `python scripts/phase1_run_all.py` (about 2 min on CPU) |
| 2. Cleaning and candidate pairs | `python scripts/phase2_run_all.py` (about 35 min on CPU, < 1.5 GB RAM) |
| 3. Similarity features | `python scripts/phase3_run_all.py` (about 5 min on CPU) |
| 4. Model, danger scoring and market audit | `python scripts/phase4_run_all.py` |
| 5. Prescription pipeline (synthetic) | run the Phase 5 steps below in order |
| 6. Validation support | `python scripts/phase6_form_pairs.py`, `python scripts/phase6_google_form.py` |
| 7. Streamlit app | `python scripts/phase7_export_app_data.py`, then `streamlit run app/streamlit_app.py` |
| 8. Brand-extension escalations | `python scripts/phase8_extension_examples.py` (examples and rule x label counts in `results/phase8/`) |
| 8. Audit-model SHAP | `python scripts/phase8_audit_shap.py` (about 1 min; needs `models/` and `data/processed/`) |
| 8. Paper figures and tables | `python scripts/phase8_paper.py` (reads `results/` only, a few seconds) |

Phase 1 runs these steps in order (each can also be run on its own):

| Script | Output |
|---|---|
| `phase1_profile_data.py` | `results/phase1_data_profile.md` |
| `phase1_parse_ismp_confused.py` | `data/ground_truth/ismp_confused_pairs.csv` |
| `phase1_parse_ismp_high_alert.py` | `data/ground_truth/ismp_high_alert.csv` |
| `phase1_match_ground_truth.py` | `data/ground_truth/ground_truth_matched.csv` |
| `phase1_build_test_sets.py` | `indian_test_pairs.csv`, `strength_pairs.csv`, `same_name_pairs.csv`, `excluded_pairs.csv`, `results/phase1_ground_truth_report.md` |

`phase1_make_quick_confirm.py` writes `data/ground_truth/review/quick_confirm.xlsx`: one best guess per unconfirmed ground-truth brand, with a Yes/No column (it never overwrites a ticked sheet). After ticking, run:

```bash
python scripts/phase1_merge_review.py --rematch   # re-matches, applies Yes/No and team notes, rebuilds the test sets, recomputes blocking recall
```

Data-quality issues are logged in `results/data_issues.md`; brand-name reuse findings are in `results/brand_name_reuse.csv`.

Phase 2 steps:

| Script | Output |
|---|---|
| `phase2_clean.py` | `data/processed/brands_clean.parquet`, `data/processed/stems.parquet`, `results/phase2_cleaning_summary.md` |
| `phase2_blocking_recall.py` | recomputes blocking recall from the saved candidates (< 1 min) |
| `phase2_blocking.py` | `data/processed/candidate_pairs.parquet`, `results/phase2_blocking_report.md`, `results/phase2_blocking_recall.json`, `results/phase2_blocking_recall_pairs.csv` |
| `phase2_run_eda.py` | executes `notebooks/01_eda_brands.ipynb`; figures in `results/figures/` |

Phase 3 steps:

| Script | Output |
|---|---|
| `phase3_features.py` | `data/processed/pair_features.parquet` (9.59M pairs × 32 features + `label_*` columns), `stem_profiles.parquet`, `unit_profiles.parquet`, `product_high_alert.parquet`, `results/phase3_features_summary.md` |
| `run_notebook.py notebooks/02_feature_distributions.ipynb` | feature distributions of known LASA pairs vs random pairs; `results/figures/phase3_feature_distributions.png` |

`label_*` columns describe what is inside the two names (for danger scoring and evaluation) and are **not** model inputs.

Phase 4 steps:

| Script | Output |
|---|---|
| `phase4_training_data.py` | `data/processed/phase4_train_pairs.parquet`, `results/phase4_training_data.md` |
| `phase4_train.py` | `models/phase4_*.joblib`, `results/phase4_cv_report.md` (grouped CV, shortcut checks) |
| `phase4_evaluate.py` | original run on the 161 Indian test pairs: `results/rq2_report.md`, `rq2_*.csv`, SHAP |
| `phase4_revision.py` | pre-declared experiments A and B (`results/rq2_revision_plan.md`): `results/rq2_revision_report.md`; audit scorer `models/phase4_audit_scorers.json` |
| `phase4_audit.py` | market audit and same-name table: `results/audit_report.md`, `rq1_*.csv`, `rq4_*.csv` (including the Critical split `rq4_critical_split.csv`); about 5 min with saved scores. `--relabel` keeps the saved scores and refreshes composition/high-alert labels after a Phase 2/3 re-run |

Danger weights and risk tiers are in `config/danger.json`.

Phase 5 steps (synthetic printed prescriptions; the strip check is future work):

| Script | Output |
|---|---|
| `phase5_generate.py` | 1000 synthetic prescriptions + JSON labels in `data/prescriptions/synthetic/`, `results/phase5_synthetic_summary.md` |
| `phase5_ocr_run.py --engine tesseract` / `--engine easyocr` | OCR of the 100-image benchmark in `data/prescriptions/ocr/<engine>/` (resumable) |
| `.venv-paddle/Scripts/python scripts/phase5_ocr_paddle.py [--limit 10]` | PaddleOCR (separate Python 3.12 environment); `--limit` bounds memory per process |
| `phase5_build_alert_index.py` | offline alert tables `data/processed/rx_*` (10–15 min) |
| `phase5_ocr_eval.py` | `results/phase5_ocr_comparison.md` (engine comparison, same matching as the checker) |
| `phase5_rx_eval.py` | `results/phase5_rx_metrics.md` (alerts before/after, recall, disambiguation) |

Alert policy (known vs possible confusion, model cutoff) is in `config/rx_alerts.json`. Summary: `results/phase5_summary.md`.
Brand-extension alerts are app-only and not part of the Phase 5 metrics; their effect on clean pages is
measured by `python scripts/phase7_alert_burden.py` (`results/app_revision_alert_check.md`).

## The app (Phase 7)

```bash
python scripts/phase7_export_app_data.py        # writes app/artifacts/ (~16 MB, derived files only)
streamlit run app/streamlit_app.py
```

Run it from the repo root so the theme in `.streamlit/config.toml` is used. Pages (no sidebar; a top bar
links them): **Home**, **Check a prescription** (photo of a printed prescription, or typed names),
**Check a new brand name** (regulator mode), **Explore the data** (market dashboard) and **About & method**.
Code: `app/streamlit_app.py` (navigation), `app/views/*.py` (pages), `app/ui.py` + `app/styles.css` (look),
`app/loaders.py` (cached data). The app works offline from `app/artifacts/` and never reads `data/raw/` or ISMP
files; the Inter font is bundled in `app/static/fonts/` (OFL 1.1), so it looks the same offline.

- OCR engine: PaddleOCR by default when `.venv-paddle` exists (about 1 minute per photo on a CPU laptop),
  Tesseract as the fast fallback (selectable on the prescription page; used automatically if PaddleOCR fails).
- Alert policy: `config/rx_alerts.json`. Known confusion, possible confusion and same-name warnings are
  warnings. Brand extensions are a soft "Check the suffix" note (no tier, not counted as a warning) unless
  the extension adds a high-alert drug or is in a different therapeutic class.
- After changing the alert index, re-run `scripts/phase7_export_app_data.py` (`app/artifacts/` is not
  refreshed automatically).

- Light / dark mode: the sun/moon button at the right end of the top bar. The default follows the system
  setting (light if unknown). The choice is kept while moving between pages and in the URL (`?theme=dark`), so
  a refresh keeps it. Colours are CSS variables generated from `app/theme.py` (`PALETTES`, WCAG AA checked in
  `tests/test_theme.py`); `.streamlit/config.toml` defines matching `[theme.light]` / `[theme.dark]` sections.

Screenshots for the report: start the app, then `python scripts/phase7_screenshots.py --theme light` and
`--theme dark` (needs `pip install playwright` and `python -m playwright install chromium`); output
`results/app_screenshots/light/` and `results/app_screenshots/dark/` (desktop and phone width). The images
directly in `results/app_screenshots/` are the earlier light-only set (app revision, 2026-10-20).

### Deploying to Streamlit Community Cloud

- Community Cloud gives an app 690 MB to 2.7 GB of memory and one Python environment, so PaddleOCR
  (about 1 GB per OCR process, separate Python 3.12 environment) does not fit reliably. **The deployed app
  uses Tesseract** (`packages.txt` installs it) and says so on the prescription page.
- Export with `python scripts/phase7_export_app_data.py --deploy`: this leaves out the ISMP-derived known
  pairs (ISMP licence: internal healthcare use only). Only `app/artifacts/` from a `--deploy` export may be
  published.
- Entry point `app/streamlit_app.py`; dependencies `app/requirements.txt`; choose Python 3.12 in the app
  settings.

## Paper material (Phase 8)

`python scripts/phase8_paper.py` writes grey-scale figures (PDF + PNG) and booktabs LaTeX tables to
`results/paper/`. Text material for the team: `results/paper/methods_notes.md`,
`results/paper/results_summary.md`, `results/paper/limitations_future_work.md`. The pharmacist-validation
(single rater) and real-prescription tables are filled from `results/phase6/`.

## Repository layout

```
config/            danger weights and tiers, alert policy
src/dawasafe/      data (parsing, cleaning), pairs (blocking), features, models, risk (danger, audit), rx (prescriptions)
scripts/           one CLI entry point per phase step
app/               Streamlit app (views, styles, bundled font; artifacts/ is generated and gitignored)
notebooks/         EDA and feature-distribution notebooks
results/           reports, metrics CSV, figures, paper material (small files only)
tests/             pytest tests
data/, models/     local only, never committed (licensing and size)
```

## Tests

```bash
pytest            # about 2 min; the app tests run only if app/artifacts/ has been exported
```

## Licensing and safety

- Raw data, ISMP files and anything extracted from them stay out of Git (`data/` and `models/` are
  gitignored). ISMP lists allow reproduction only for internal healthcare use.
- All user-facing output is decision support, not medical advice, and tells the user to confirm with their
  doctor or pharmacist. Nothing in the app recommends switching, stopping or substituting a medicine.
