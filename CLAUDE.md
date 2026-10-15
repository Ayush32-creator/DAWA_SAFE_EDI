# CLAUDE.md — DawaSafe Project Guide

This file gives you (Claude Code) the full context for this project. Read it completely before doing any work, and re-read the relevant phase section before starting each phase.

---

## 1. Project at a glance

**Name:** DawaSafe (working name; may be renamed)
**Full title:** *DawaSafe: A Machine Learning System for Detecting Look-Alike/Sound-Alike Medicine Brand Names in India*
**Team:** 4 students, CSE (AI & ML), Vishwakarma Institute of Technology, Pune. Semester-long EDI (Engineering Design and Innovation) project; the goal is a working system plus a research paper for an IEEE/Springer (Scopus-indexed) conference.
**Timeline:** 12 weeks.
**Hardware:** ordinary laptops, **no GPU**, ~8–16 GB RAM. Everything must run on CPU. (Google Colab is an optional fallback, never a requirement.)

---

## 2. The problem

India has 2.5 lakh+ medicine brands. Many have nearly identical names but contain completely different drugs, e.g. **Olvance** (olmesartan, blood pressure) vs **Oleanz** (olanzapine, antipsychotic). Indian prescriptions usually mention only the brand name, often in unclear handwriting, so pharmacists and patients can dispense or take the wrong drug. These are called **look-alike/sound-alike (LASA)** drug names.

Key facts for motivation (cite in the paper):
- A Lancet Regional Health – Southeast Asia article (Neelakantan, Sharma, Kulkarni, 2024) says LASA names in India have seen very little research and calls out the regulator.
- A survey of 137 postgraduate residents found 39% of medication errors were due to LASA names.
- The US FDA screens proposed drug names with phonetic + orthographic analysis (the POCA tool). India's regulator (CDSCO) has no such tool.
- In 2026 CDSCO opened a stakeholder consultation on **brand-name extensions** ("Plus", "Forte", "DS", "MR", "-D", "-H") that contain different drugs. No automated tool was announced. This makes the project timely.
- Existing Indian studies (Wal 2010, Paramathma 2015, hospital incident studies) are **descriptive and manual**: they list confusable pairs and recommend action, but build no automated tool. Wal 2010 explicitly calls for "sophisticated and effective methods for determining the likelihood of confusion". **That is the gap this project fills.**

**Why a simple search isn't enough:** a search confirms the name you already read; it never warns you that you may have misread it. DawaSafe catches the mistake you don't know you made, and lets regulators screen names before launch.

---

## 3. What DawaSafe does (user-facing)

1. **Market-wide audit:** scans all Indian brands, finds pairs whose names look or sound alike but contain different drugs, and ranks them by danger.
2. **Prescription checker:** reads a photo of a **printed** prescription / e-prescription / pharmacy bill (OCR), flags confusable medicines, explains what each drug is and the risk of a mix-up, and uses clues (strength, dosage form, co-prescribed drugs) to suggest which medicine was more likely intended. It always tells the user to **confirm with the doctor/pharmacist**. It never tells a user to switch or stop a medicine.
3. **Strip check:** compares the prescription with a photo of the medicine strip actually received and alerts on a mismatch (e.g. prescribed Olvance, received Oleanz).
4. **Regulator mode:** given a *proposed* new brand name, lists existing brands it could be confused with, with risk scores (like the FDA's name screening).
5. **Same-name warning:** flags cases where the *identical* brand name is used for different drugs (e.g. Medzol = midazolam or pantoprazole; Flucor; Linamac). Name similarity can't catch these, so this is a separate lookup.

All output is **decision support, not medical advice**, and must say so.

---

## 4. Research questions and contributions

- **RQ1 (Scale):** How many LASA brand pairs with *different compositions* exist in the Indian market, and in which therapeutic areas?
- **RQ2 (Method):** Does a learned model combining many similarity signals detect confusable names better than classic single measures (Levenshtein, Soundex/Metaphone, Jaro-Winkler, FDA-style average)?
- **RQ3 (Indian context):** Does adding **Indian-pronunciation-aware** similarity improve detection?
- **RQ4 (Danger):** Which drug classes and confusion types (different companies, brand extensions, strength variants) produce the highest-risk pairs?

**Contributions (to our knowledge):**
1. First large-scale ML-based audit of LASA brand names in the Indian market.
2. An Indian-pronunciation-aware similarity method, with ablation evidence.
3. A clinical danger-weighted risk ranking of confusable pairs.
4. An open-source screening tool for pharmacists, patients and regulators, including prescription OCR and strip matching.

---

## 5. Architecture and workflow

```
┌─────────────────────────────┐
│ 1. Raw data (Kaggle, ISMP,  │
│    ground-truth pairs)      │
└──────────────┬──────────────┘
               ▼
┌─────────────────────────────┐
│ 2. Cleaning: brand stems,   │
│    variants, compositions   │
└──────────────┬──────────────┘
               ▼
┌─────────────────────────────┐
│ 3. Candidate pair generation│  (blocking: avoid billions of comparisons)
└──────────────┬──────────────┘
               ▼
┌─────────────────────────────┐
│ 4. Similarity features      │  spelling + sound + Indian accent
│                             │  + handwriting look-alike
└──────────────┬──────────────┘
               ▼
┌─────────────────────────────┐
│ 5. Confusability model      │  LightGBM / LR vs baselines  → RQ2, RQ3
└──────────────┬──────────────┘
               ▼
┌─────────────────────────────┐
│ 6. Danger scoring           │  composition + class + high-alert → RQ4
└──────────────┬──────────────┘
               ▼
┌─────────────────────────────┐
│ 7. Market-wide audit        │                              → RQ1
└──────────────┬──────────────┘
               ▼
┌─────────────────────────────┐     ┌──────────────────────────────┐
│ 8. Validation (known pairs, │     │ Prescription pipeline:       │
│    pharmacist ratings, real │◄────│ synthetic Rx → OCR → match   │
│    prescriptions)           │     │ → alerts → context → strip   │
└──────────────┬──────────────┘     └──────────────────────────────┘
               ▼
┌─────────────────────────────┐
│ 9. Streamlit app (4 tabs)   │
└─────────────────────────────┘
```

---

## 6. Data sources

All raw files live in `data/raw/`. Inspect each file's real columns before using it; do not assume column names.

| File / source | Use |
|---|---|
| **A-Z Medicine Dataset of India** (Kaggle, Shudhanshu Singh) | Main brand table: name, composition, manufacturer, price, pack, discontinued flag. Prices are as of ~2022. |
| **250k Medicines: Usage, Side Effects and Substitutes** (Kaggle, same author) | Uses, side effects, therapeutic/chemical/action class → danger scoring and risk explanations in the app. |
| **Indian Medicine Data** (Kaggle, mohneesh7) | Extra: sub-category, salt composition, side effects, interactions. |
| **ISMP List of Confused Drug Names** (latest PDF) | **Training positives.** Each pair appears twice (A→B and B→A): deduplicate. Uses tall-man letters (aMILoride): lowercase. Mostly US names. |
| **ISMP High-Alert Medications** (acute care; plus community/ambulatory if present; latest PDFs) | Drugs/classes where errors cause serious harm → danger tiers. |
| **LASA_ground_truth_pairs.xlsx** | **Indian test ground truth.** Sheets: README, Medindia_2016 (39), Wal_2010 (38), Paramathma_2015 (55), Hospital_List (63), Lancet_2024 (4), All_Pairs. See notes below. |
| **Roboflow "Medicine_Strips"** (104 images, CC BY 4.0) | Part of the strip-check test set. |
| Team photos of medicine strips | Strip-check test set. |
| Synthetic prescriptions (generated in Phase 5) | Main prescription test set (1000 images). |
| 20–40 real prescriptions (collected by the team) | Real-world check. Arrive already anonymized. |

**Ground-truth spreadsheet notes:**
- `different_drug`: Yes = different active ingredients; No = same drug; Partial = same base drug in a different combination; Unknown.
- `likely_us_brand = Yes` (9 Wal pairs): **exclude** from the Indian-only test set.
- Hospital_List has `use_for`: **Name similarity** and **Brand extension** pairs test the name model. **Strength confusion** pairs (same drug, different dose) are for the prescription checker's strength logic. **Packaging only** pairs have dissimilar names: **exclude from the name test**, report as a limitation.
- Generic names marked "(verify)" or "(likely)" must be confirmed against the Kaggle data.
- Lancet_2024 includes identical-name-different-drug cases (Medzol, Flucor, Linamac): use for the same-name warning, not for similarity metrics.
- `notes` records known source errors (wrong class, typos, withdrawn drugs). Sources are kept as published; corrections go in new columns.
- `in_kaggle` is empty: filling it is a Phase 1 task.

---

## 7. Folder structure

```
dawasafe/
├── CLAUDE.md
├── README.md
├── requirements.txt
├── .gitignore              # must include data/ and models/
├── data/
│   ├── raw/                # original downloads, never modified
│   ├── interim/            # intermediate files
│   ├── processed/          # final clean tables
│   ├── ground_truth/       # ground-truth pairs, ISMP CSVs
│   └── prescriptions/      # synthetic/, real/, strips/
├── notebooks/              # EDA and analysis, numbered (01_eda.ipynb …)
├── src/dawasafe/
│   ├── data/               # loading, cleaning, normalization
│   ├── pairs/              # blocking / candidate generation
│   ├── features/           # similarity features, Indian normalizer
│   ├── models/             # training, baselines, evaluation, SHAP
│   ├── risk/               # danger scoring, audit
│   ├── rx/                 # synthetic generator, OCR, matching, context, strip check
│   └── utils/
├── scripts/                # CLI entry points for each phase
├── models/                 # saved models
├── results/                # metrics JSON/CSV, figures, tables for the paper
├── app/                    # Streamlit app
└── tests/                  # pytest tests
```

---

## 8. Tech stack

Python 3.10+, pandas, numpy, rapidfuzz, jellyfish (Soundex, Metaphone, NYSIIS, Jaro-Winkler, Levenshtein), scikit-learn, lightgbm, shap, matplotlib/seaborn/plotly, openpyxl, pdfplumber or pdftotext (ISMP parsing), Pillow + albumentations/OpenCV (synthetic prescriptions), EasyOCR (compare with PaddleOCR and Tesseract), streamlit, pytest.
Optional: `abydos` (extra phonetic algorithms). **Not used:** `indic-transliteration` for brand names (it expects ITRANS/Harvard-Kyoto input, not English spellings; Devanagari transliteration is future work only).

---

## 9. Ground rules (always follow)

1. **Never fabricate data, results or citations.** If something is missing or uncertain, say so and mark it (e.g. `needs_review`).
2. **Never modify files in `data/raw/`.** Write outputs to `interim/` or `processed/`.
3. **Licensing:** ISMP PDFs allow reproduction only for internal healthcare use. Never commit raw data, ISMP files or extracted ISMP lists to a public repo. `data/` and `models/` stay in `.gitignore`.
4. **Medical safety:** all user-facing text is decision support, not medical advice. Always say "confirm with your doctor or pharmacist". Never recommend switching, stopping or substituting a medicine.
5. **CPU only.** Keep memory use reasonable (downcast dtypes, chunk large operations).
6. **Reproducibility:** fixed random seeds, all paths relative to the repo root, each phase runnable from a script in `scripts/`.
7. **Synthetic data:** synthetic prescriptions are for testing the pipeline; real-prescription results are reported separately. Never mix them in reported metrics.
8. **Stop at the end of each phase.** Summarize what was done, the outputs, any problems and open questions, then wait for review before starting the next phase.
9. **Ask before making decisions that change the research design** (thresholds, excluding data, changing evaluation sets). Small engineering choices you can make yourself; note them.
10. **Write tests** for core functions (normalizer, cleaning, feature functions, matching).
11. **Explain your code** with clear docstrings; the team must be able to explain every module in reviews.

**Human-only tasks (do not attempt; you may prepare materials for them):** contacting pharmacists, running the rating study, collecting/anonymizing real prescriptions, choosing the conference, final paper writing.

---

## 10. Phase-by-phase plan

### Phase 1 — Data preparation & ground truth (Weeks 1–2)

**Goal:** all data loadable, ISMP lists as CSV, ground truth matched to the Kaggle data.

Tasks:
1. Set up the folder structure, `requirements.txt`, `.gitignore`, `README.md`.
2. Load and profile each Kaggle file: rows, columns, missing values, duplicates, the discontinued flag. Save a short profile report to `results/phase1_data_profile.md`.
3. **Parse the ISMP Confused Drug Names PDF** → `data/ground_truth/ismp_confused_pairs.csv` with columns `name_a, name_b, source`. Lowercase tall-man letters, strip parenthetical notes into a separate column, **deduplicate symmetric pairs**. Report the final pair count. Spot-check 20 rows against the PDF.
4. **Parse the ISMP High-Alert PDF(s)** → `data/ground_truth/ismp_high_alert.csv` with columns `item, type (class|drug), setting (acute|community), examples`.
5. **Fill `in_kaggle`** for every brand in the ground-truth spreadsheet: exact match on normalized names, then fuzzy match (rapidfuzz). Output `data/ground_truth/ground_truth_matched.csv` with `in_kaggle_a/b` (exact | fuzzy | not_found), the matched Kaggle name and composition, and the match score. Where a generic is "(verify)"/"(likely)" and a match is found, fill `generic_verified_a/b`. Fuzzy matches below a confident threshold → `needs_review`.
6. Build the **Indian test set** `data/ground_truth/indian_test_pairs.csv`: exclude `likely_us_brand = Yes`, exclude `use_for` = Packaging only / Strength confusion, exclude identical-name cases. Keep a separate `strength_pairs.csv` and `same_name_pairs.csv`.
7. Report: total usable Indian pairs, how many found in Kaggle, how many need manual review.

**Outputs:** profile report, ISMP CSVs, matched ground truth, Indian test set.
**Check:** if fewer than ~80 usable Indian pairs remain, flag it (the team will add another hospital list).

### Phase 2 — Cleaning & candidate pairs (Weeks 3–4)

**Goal:** a clean brand table and a manageable candidate pair list.

Cleaning:
1. Brand stem extraction: `"Augmentin 625 Duo Tablet"` → `stem = augmentin`, `variant = duo`, `strength = 625`, `form = tablet`. Remove strengths, units, dosage forms, pack info.
2. **Keep meaningful suffixes** as a `variant` field: `-D, -DSR, -CV, -H, -AM, -AT, -P, -SP, Plus, Forte, DS, MR, XR, SR, OD, DT, SF, Duo, DDS`. (Pan vs Pan-D is itself a risk.)
3. Composition normalization → sorted ingredient set + separate dose info. Build a spelling map for the top ~100 ingredients (amoxycillin→amoxicillin, paracetamol/acetaminophen, etc.) plus fuzzy matching.
4. Handle discontinued products (keep, but flag), duplicates, junk rows.
5. Attach therapeutic/action class from the 250k dataset where possible.
6. EDA notebook: brand counts, top manufacturers, classes, name lengths, how many brands share a stem across different compositions.

Candidate pairs (blocking):
1. Character 2–3-gram TF-IDF + nearest neighbours (top 20–30 per brand stem).
2. Phonetic blocking: same Double Metaphone/Metaphone code.
3. Prefix blocking: same first 3 letters.
4. Brand-extension pairs: same stem, different variant.
5. Union, deduplicate, drop self-pairs. Work at the **stem/variant** level to keep counts manageable.
6. **Blocking recall:** what fraction of Indian ground-truth pairs appear among the candidates? Target > 90%; if lower, adjust and report.

**Outputs:** `data/processed/brands_clean.parquet`, `data/processed/candidate_pairs.parquet`, EDA notebook, blocking recall in `results/`.

### Phase 3 — Similarity features (Weeks 4–5)

**Goal:** one feature row per candidate pair.

Feature groups (compute on cleaned stems; keep variant info separately):
- **A. Spelling (look-alike):** normalized Levenshtein, Damerau-Levenshtein, Jaro-Winkler, LCS ratio, bigram and trigram Dice overlap, prefix match length, suffix match length, length difference.
- **B. Sound (sound-alike):** Soundex match, Metaphone match, NYSIIS match, edit distance between phonetic codes.
- **C. Indian accent (our novelty):** a rule-based `indian_normalize()` function applied before computing A/B scores again. Initial rules (ordered: longer patterns first): `ph→f`, `ck→k`, `w→v`, `z→j`, `x→ks`, `q→k`, `c(?=[eiy])→s`, `c→k`, `sh→s`, `th→t`, `(ee|ea|ie)→i`, `(oo|ou)→u`, final `y→i`, collapse double letters. Keep rules in a config list, documented, each with a comment on the Indian English pronunciation feature it models. Unit-test it (e.g. Zincovit ≈ Jincovit).
- **D. Handwriting look-alike:** weighted edit distance where easily confused letter groups cost less (rn↔m, cl↔d, a↔o, u↔v, n↔h, i↔l, e↔c, g↔q, 1↔l).
- **Variant features:** same stem?, variant differs?, one is a suffix-extension of the other.
- **Composition labels (not model inputs, used for danger and evaluation):** same composition / same ingredients different dose / different ingredients same class / different class / either drug high-alert.

**Outputs:** `data/processed/pair_features.parquet`, a notebook comparing feature distributions for known LASA pairs vs random pairs, unit tests.

### Phase 4 — Model, danger scoring & market audit (Weeks 6–8)

**Goal:** answer RQ1–RQ4.

1. **Training data:** positives = ISMP confused pairs (features computed the same way); negatives = random brand pairs + hard negatives (similar-looking pairs not known to be confused). Keep the Indian ground truth **only for testing**.
2. **Baselines:** Levenshtein alone, Soundex/Metaphone alone, Jaro-Winkler alone, FDA-style average of spelling + phonetic scores.
3. **Models:** Logistic Regression and LightGBM → confusability score 0–1. Fixed seeds, cross-validation on training data.
4. **Evaluation on the Indian test set:** ROC-AUC, PR-AUC, Recall@K, Mean Reciprocal Rank (rank each ground-truth partner among a brand's candidates), precision/recall/F1 at a chosen threshold. Results table: baselines vs models. → **RQ2**
5. **Transfer check:** trained on international ISMP pairs, tested on Indian pairs; report this explicitly.
6. **Ablation:** retrain without group C (Indian accent) features; compare. → **RQ3**
7. **SHAP:** global importance, plus per-pair explanations used later in the app.
8. **Danger scoring:** Risk = confusability × clinical danger. Danger levels: same composition (low) < same ingredients different dose (medium) < different ingredients same class (medium-high) < different class (high) < either drug on the high-alert list (highest). Output tiers 🔴 Critical / 🟠 High / 🟡 Moderate / 🟢 Low. Keep the weights in a config file; document them.
9. **Market audit:** total confusable pairs with different compositions; counts per tier; breakdown by therapeutic class; confusion types (different companies, same company, brand extensions, strength variants); top 25 most dangerous pairs; how many brand extensions contain different drugs (relevant to CDSCO's consultation). → **RQ1, RQ4**
10. **Same-name table:** identical brand names mapped to different compositions in the Kaggle data.

**Outputs:** `models/`, `results/rq1…rq4` tables (CSV) and figures (PNG), `results/audit_report.md`.
**Mid-semester Review 1 (end of week 6):** prepare a short summary with data, cleaning, features, baseline and first model results.

### Phase 5 — Prescription pipeline (Weeks 4–9, parallel)

**Goal:** photo of a printed prescription or strip → correct alerts.

**5a. Synthetic prescription generator (weeks 4–5)**
- 5–8 templates: clinic letterhead, hospital OPD slip, e-prescription printout, pharmacy bill.
- Several fonts (sans, serif, monospace, narrow), different layouts (table vs numbered list, with/without dosage columns).
- 3–6 medicines each, real brands + real strengths from the clean table, dosing patterns (1-0-1, etc.), fake doctor/clinic/patient details (clearly fictional).
- Difficulty split roughly evenly: **clean** (scan), **medium** (slight tilt, mild blur, uneven light), **hard** (strong blur, shadows, folds, low resolution, phone noise).
- Content mix: ~50% contain at least one known LASA brand, ~50% none (to measure false alarms); ~10–15% include strength/form clues for the disambiguation test.
- Strip-mismatch cases: prescription + a rendered "strip" label image where the strip is the LASA partner (mismatch) or the same brand (match).
- Generate **1000 prescriptions**, each with a JSON label: brands, strengths, forms, expected alerts, difficulty, template id. Fixed seed.

**5b. OCR + matching (weeks 6–7)**
- Compare EasyOCR, PaddleOCR and Tesseract on 100 synthetic images; pick the best for accuracy vs speed on CPU.
- Extract medicine lines, then fuzzy-match tokens to the brand database (with strength/form parsing).

**5c. Alerts, context, strip check (weeks 8–9)**
- For each matched brand: look up confusable partners (Phase 4 scores), danger tier, same-name warnings.
- **Context disambiguation:** use strength (does it exist for both brands?), dosage form, and co-prescribed drug classes to estimate which brand was more likely intended. Output a likelihood plus explanation, never a certainty.
- **Strip check:** OCR the strip, compare with the prescription, flag mismatches (especially LASA-partner swaps).
- Metrics, reported separately for clean / medium / hard and for real prescriptions: OCR character accuracy, brand match accuracy, alert precision/recall, disambiguation accuracy, mismatch detection rate.

**Outputs:** `data/prescriptions/synthetic/` (images + JSON), `src/dawasafe/rx/`, `results/rx_metrics.*`.

### Phase 6 — Validation support (Weeks 6–10, parallel)

The team runs the human parts; you prepare and analyse.
1. Select ~200 pairs for the pharmacist rating form: a stratified mix of high, medium and low model scores, shuffled, with no scores shown. Export `results/pharmacist_form_pairs.csv` (pair id, brand A, brand B; compositions in a hidden key file).
2. When ratings arrive (CSV): Fleiss' kappa across raters; model precision/recall/F1 against the majority vote; error analysis of false positives/negatives with reasons.
3. Run the prescription pipeline on the 20–40 real anonymized prescriptions (labels typed by the team); compare with synthetic results.

**Outputs:** form pairs CSV, validation tables, error analysis notes.

### Phase 7 — Streamlit app (Weeks 9–10)

Tabs:
1. **Prescription check:** upload a photo or type brand names → flagged medicines, what each drug is (composition, use), risk tier, why they're similar (SHAP-based plain-English reason), likely intended drug with explanation, "confirm with your doctor/pharmacist".
2. **Strip check:** prescription photo + strip photo → match or mismatch alert.
3. **Regulator mode:** proposed brand name → clashing existing brands, risk scores, reasons.
4. **Market dashboard:** risky pairs by class/tier, top dangerous pairs, filters.

Requirements: visible disclaimer ("Decision support and research only, not medical advice"); fast on CPU (precompute partner lists); works offline from processed files; deployable to Streamlit Community Cloud (only small processed artifacts, no raw/ISMP data in the deployment). Also record a short demo video script.

### Phase 8 — Paper support (Weeks 10–12)

1. Generate final figures (consistent style, readable in black & white) and LaTeX-ready tables into `results/paper/`.
2. Write `results/paper/methods_notes.md`: exact data counts, preprocessing steps, feature list, model settings, evaluation protocol, so the team can write the Methods section accurately.
3. A results summary per RQ with the key numbers.
4. Limitations list: old ground-truth sources, synthetic prescriptions, printed-only OCR (handwriting is future work), packaging look-alikes excluded, Kaggle data from ~2022, Indian accent rules cover common merges, not regional accents.
5. Future work list: handwritten prescription OCR, packaging look-alike detection (image-based), regional-language pronunciation rules, Devanagari transliteration, integration with pharmacy/hospital software.
6. Clean up the repo: README with setup and how to run each phase, tests passing, requirements pinned.

The team writes the paper itself; you provide accurate material.

---

## 11. Evaluation summary (reference)

| What | Metrics |
|---|---|
| Name model (Indian test set) | ROC-AUC, PR-AUC, Recall@K, MRR, P/R/F1; baselines vs models; ablation |
| Blocking | Recall of ground-truth pairs among candidates |
| Pharmacist validation | Fleiss' kappa, P/R/F1 vs majority vote |
| Prescription pipeline | OCR accuracy, match accuracy, alert P/R, disambiguation accuracy, mismatch detection; by difficulty and synthetic vs real |

---

## 12. How to work with the team

- Start each phase by restating its goal and listing the steps you'll take.
- Follow the Git workflow in section 13.
- End each phase with: what was done, files produced, key numbers, problems, open questions. Then stop.
- If data quality issues appear (wrong compositions, odd duplicates), log them in `results/data_issues.md` instead of silently fixing or dropping data.

---

## 13. Git workflow (always follow)

The project uses a private GitHub repo (`origin`, branch `main`).

1. **First commit only after `.gitignore` exists** and contains at least: `data/`, `models/`, `__pycache__/`, `*.pyc`, `.ipynb_checkpoints/`, `.env`, `.venv/`, `venv/`. Raw data, ISMP files, prescriptions and model files must never enter Git history.
2. **Commit after each working step** within a phase (a script runs, tests pass, an output is produced). Small, focused commits with clear messages, e.g. `phase1: parse ISMP confused drug names into CSV`.
3. **Before every commit**, run `git status` and check that nothing from `data/`, `models/` or any ISMP/PDF/prescription file is staged. If something is, unstage it and fix `.gitignore` first.
4. **At the end of each phase**, after writing the phase summary:
   - make sure tests pass and all phase scripts run,
   - commit any remaining work (`phase N: complete`),
   - **push to `origin main`**,
   - tag the commit `phase-N` (`git tag phase-N && git push origin phase-N`) so the team can return to any phase.
5. If a push fails (authentication, conflicts with a teammate's work), stop and report it; never force-push.
6. Small result files needed for the paper (metrics CSV/JSON, figures in `results/`) may be committed. Large generated files (synthetic prescription images, parquet tables) stay out of Git.
