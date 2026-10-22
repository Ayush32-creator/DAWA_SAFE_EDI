# Phase 7 summary: Streamlit app

> **Update 2026-10-23:** the high-alert matching fix (`results/data_issues.md` rows 49–50: opioid combinations, paracetamol/acetaminophen spelling) changed some numbers quoted below. Current values and a before/after table: `results/paper/methods_notes.md` section 6a and `results/paper/results_summary.md`. This record is otherwise kept as written.

Run locally: `python scripts/phase7_export_app_data.py`, then `streamlit run app/streamlit_app.py` (README, "The app").

## 1. What was built

| Part | Code | Notes |
|---|---|---|
| App entry, sidebar, disclaimer | `app/streamlit_app.py` | Red disclaimer bar on every page plus a sidebar note: "Decision support and research only, not medical advice ... confirm with your doctor or pharmacist ... do not stop, switch or change any medicine". |
| Tab 1, prescription check | `app/tab_prescription.py` | Photo upload (OCR) or typed names. Per medicine: composition, class, use; **known confusion** (red) and **possible confusion** (blue, softer wording); risk tier; likely intended brand with clues, or "Uncertain: both are possible"; plain-English reasons; same-name warning; lines that look like medicines but match no brand are listed, so nothing is dropped silently. |
| Tab 2, strip check | `app/streamlit_app.py` | Placeholder (postponed by the team). |
| Tab 3, regulator mode | `app/tab_regulator.py`, `src/dawasafe/risk/screen.py` | Proposed name → closest existing brands from the Phase 2 blockers, scored by the frozen Phase 4 audit scorer, with reasons. Optional intended ingredients and class give each clash a danger tier (base ingredients compared, so olmesartan medoxomil = olmesartan; doses not compared). Reports when the name already exists. CSV download. |
| Tab 4, market dashboard | `app/tab_dashboard.py` | Follows the Phase 4 reporting decisions: headline strict count (138,395; 7,760 with a high-alert drug), brand extensions with different drugs (27,581 stems), same-name brands (2,187), CDSCO 2026 note, tier table, threshold curve, classes, confusion types, filterable table of the strict-count pairs, top 25 as illustrative only with the instability note. Brand-name pairs only (generic-chain products excluded). |
| Explanations | `src/dawasafe/models/explain.py` | LightGBM `pred_contrib` (exact TreeSHAP) summed per feature group; each reason quotes a fact checked against the names (shared start/end, same sound code, same Indian pronunciation, handwriting similarity). Brand extensions always get a "Same brand" fact (the model scores extensions down). |
| OCR in the app | `src/dawasafe/rx/ocr.py` | PaddleOCR is the default when `.venv-paddle` exists. It runs as a subprocess per photo (about 1 minute on the project laptop, including model loading) and falls back to Tesseract automatically, telling the user, if it fails. Tesseract is selectable in the sidebar. |
| App data | `scripts/phase7_export_app_data.py` → `app/artifacts/` (gitignored, 15.5 MB) | Derived files only (no raw data, no ISMP files). `--deploy` drops the 30 ISMP-derived known pairs. |
| Tests | `tests/test_app.py` (6), plus new tests in `tests/test_rx.py` | Headless `AppTest` runs of the real app (start, disclaimer, four tabs, dashboard numbers, typed-name alerts without switch/stop wording, regulator screening) and unit tests for screening and reasons. Full suite: **136 passed**. |
| Docs | README (app, PaddleOCR Python 3.12 environment, deployment), `results/phase7_demo_script.md` | |

Checked by hand in the browser: all four tabs; typed names (Telma-AM, Pionorm, Uloric); upload of synthetic `rx_0001.jpg` with Tesseract (6/6 medicines read, the expected Indozid/Indocid known confusion shown with strength and form clues).

## 2. Fixes made while building the app

- **Brand-unit compositions:** medicines and known partners were shown with the stem's composition (Telma AM and Telma H both as "telmisartan"). The checker now uses variant-level composition and class (`rx_unit_info.parquet`), and names include the variant. **The Phase 5 metrics were re-run and are unchanged** (all summary numbers identical; on one page the two likelihoods shifted slightly with the same outcome).
- **Memory:** the partner table is stored as categories (about 70 MB → 17 MB). The app peaks at about 540 MB after all tabs are used (measured outside Streamlit, plus Streamlit's own overhead). The regulator index (about 15 s to build) is built only when that tab is first used.
- The banner, label and explanation wording fixes are in the commit log.

## 3. Streamlit Community Cloud check (team question from Phase 5)

Official limits ([Streamlit docs](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app), figures from February 2024, may change): CPU 0.078-2 cores, **memory 690 MB minimum, 2.7 GB maximum**, storage up to 50 GB; one Python environment per app.

**Conclusion: PaddleOCR does not fit reliably.** It needs about 1 GB per OCR process on top of the app (about 540 MB), plus its own Python 3.12 environment. The deployed version therefore uses **Tesseract** (`packages.txt`), and the sidebar says: "This version reads photos with Tesseract only (PaddleOCR is not available here). Tesseract is less accurate on blurred or dark photos." The app itself (about 540 MB) is below the 690 MB minimum, but not by much.

## 4. Not done in this phase

- **The actual deployment.** Community Cloud deploys from the GitHub repository, but `app/artifacts/` is gitignored (CLAUDE.md: generated parquet tables stay out of Git). Deploying needs a team decision (section 6) and the team's Streamlit account (an outward-facing step).
- Strip check (postponed by the team).
- PaddleOCR was not run inside the app's browser session during this check (memory); it was tested through the same subprocess call (first call 119 s cold, 64 s warm; one call crashed with an access violation while memory was low, the case the automatic Tesseract fallback covers).

## 5. Limitations

- The model's confusability is weak on Indian pairs (Phase 4), so regulator-mode scores are a screening aid. The app says so.
- Context clues (strength, form, co-prescribed class) use fixed heuristic weights.
- Printed prescriptions only; catalogue prices and products as of about 2022.

## 6. Open questions for the team

1. **Deployment data:** commit the `--deploy` export of `app/artifacts/` (15.5 MB, ISMP-pair-free) to the private repo, ideally on a separate `deploy` branch so `main` stays free of generated files? Or keep the app local-only for the demo?
2. **ISMP-derived labels in the deployed app:** the per-pair high-alert flags and the top-25 table name ISMP high-alert *categories* (e.g. "opioids", "inotropic medications"). These are derived labels, not the ISMP list, but please confirm they may appear in a public deployment.
3. **Strip check:** decide now that the app works, or move it to future work.
