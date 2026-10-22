# Phase 5 summary: prescription pipeline (strip check deferred)

> **Update 2026-10-23:** the high-alert matching fix (`results/data_issues.md` rows 49–50: opioid combinations, paracetamol/acetaminophen spelling) changed some numbers quoted below. Current values and a before/after table: `results/paper/methods_notes.md` section 6a and `results/paper/results_summary.md`. This record is otherwise kept as written.

Synthetic printed prescriptions only. Real prescriptions are evaluated separately in Phase 6 and never mixed into these numbers. The strip check (5c) was skipped at the team's request.

Detailed tables: `results/phase5_synthetic_summary.md` (5a), `results/phase5_ocr_comparison.md` (5b), `results/phase5_rx_metrics.md` (5c); per-page rows in `results/phase5_rx_per_page.csv` and `results/phase5_ocr_per_image.csv`.

## 1. What was built

| Step | Code | Output |
|---|---|---|
| 5a synthetic prescriptions | `src/dawasafe/rx/synth.py`, `rx/degrade.py`, `scripts/phase5_generate.py` | 1000 images + JSON labels in `data/prescriptions/synthetic/` (gitignored), seed 42 |
| 5b OCR | `rx/ocr.py`, `scripts/phase5_ocr_run.py`, `scripts/phase5_ocr_paddle.py` | OCR output for the 100-image benchmark in `data/prescriptions/ocr/` |
| 5b matching | `rx/match.py` | medicine lines → catalogue stem, variant, strength, form |
| 5c alerts and context | `rx/alerts.py`, `rx/pipeline.py`, `config/rx_alerts.json`, `scripts/phase5_build_alert_index.py` | offline lookup tables in `data/processed/rx_*` |
| 5c evaluation | `scripts/phase5_ocr_eval.py`, `scripts/phase5_rx_eval.py` | results files listed above |

Synthetic set: 1000 prescriptions (334 clean / 333 medium / 333 hard; 6 templates; 4 font families), 4,499 medicines. 500 pages contain a brand from the verified Indian ground truth, 500 do not, and 120 are disambiguation cases (a strength or form that exists for the written brand but not for its partner). All people and clinics are fictional; medicines are real A-Z brands.

## 2. OCR engine comparison (5b)

100 benchmark images (34 clean, 33 medium, 33 hard), CPU, one engine at a time.

| Engine | Brand match (clean / medium / hard / all) | Stem + variant (all) | Char. accuracy (all) | False matches per page | Seconds per image |
|---|---|---|---|---|---|
| **PaddleOCR 3.7** (PP-OCRv5 mobile) | 1.00 / 1.00 / 0.98 / **0.99** | 0.98 | 0.997 | 0.00 | 20.4 |
| Tesseract 5.4 | 1.00 / 0.96 / 0.09 / 0.68 | 0.65 | 0.72 | 0.03 | 1.0 |
| EasyOCR 1.7.2 | 0.80 / 0.75 / 0.16 / 0.57 | 0.53 | 0.72 | 0.09 | 41.0 |

- **Chosen engine: PaddleOCR** (most accurate at every difficulty level, no false brand matches). Tesseract is about 20× faster and matches PaddleOCR on clean pages, so it is the fast fallback. PaddleOCR needs a separate Python 3.12 environment (`.venv-paddle`), which affects the Phase 7 deployment.
- **Hard images are reported as they are.** Tesseract and EasyOCR fail on them, PaddleOCR does not. We will compare them against real prescriptions in Phase 6 to see whether the synthetic "hard" level matches real phone photos.
- Memory: the first PaddleOCR run was stopped by the system at 58/100 images because the laptop ran low on memory. The remaining 42 were run alone, in separate processes of 10 images each, and completed. All three engines cover the same 100 pages.
- Bug fixed before the final run: the pattern that trims dosing and price columns from a medicine line had literal backspace characters in place of its `\b` word boundaries. With the fix, Tesseract stem + variant accuracy on clean pages rose from 0.66 to 0.96. "Nasal Spray <brand>" lines are now also read.
- Re-run 2026-10-20 after the app revision fixed variant matching (a printed suffix is now matched to the catalogue unit ignoring release codes, "Pan D" -> "Pan-D Capsule PR", and "PanD" written without a space is split into Pan + D instead of being fuzzy-matched to another brand). Effect on these tables: PaddleOCR brand match on hard pages 0.973 -> 0.980 (all 0.991 -> 0.993; stem + variant 0.979 -> 0.982), Tesseract stem + variant 0.648 -> 0.651, EasyOCR 0.520 -> 0.522. Under the old "before" policy, PaddleOCR hard pages get slightly more partner alerts per page (10.55 -> 10.82) because more medicines are matched; no figure under the current (after) policy and no recall, precision or false-alarm figure in section 3 changed. Full tables: `results/phase5_rx_metrics.md`.
- Revision 2026-10-21: `scripts/phase5_ocr_eval.py` now matches brands exactly as the checker does (matcher with brand-unit suffixes, then variant resolution) and pools brand-match accuracy over all medicines of a difficulty level. `results/phase5_ocr_comparison.md` therefore gives the same brand-match figures as `results/phase5_rx_metrics.md` (PaddleOCR hard 0.980, all 0.993; stem + variant 0.982). Before, it used the bare matcher and a per-page mean (PaddleOCR hard 0.970). Use these updated figures in the paper.

## 3. Alerts (5c)

### Alert policy (team decision, 2026-10-18)

- **Known confusion**: the brand and partner are a published pair, always shown prominently. Sources: the verified Indian ground truth (both brands in A-Z; 205 brand stems) and ISMP pairs whose both names are A-Z brand stems with different compositions in the Indian products (30 pairs, mostly US brands also sold in India; same-name ISMP entries such as Betadine/Betadine dropped). Pairs are stored at stem + variant level, so brand-extension pairs such as Telma-AM / Telma-H work.
- **Possible confusion** (model): Phase 4 partners with score ≥ 0.9 (and brand extensions with different drugs), **Critical tier only, at most 2 per medicine**, with softer wording ("a model estimate, not a known error").
- Settings in `config/rx_alerts.json`. **Nothing was tuned on the synthetic pages.** The final app cutoff will be set from the Phase 6 pharmacist ratings.
- *Before* = every partner in the index plus the known pairs (the policy before this decision), reported for comparison.
- **Brand-extension alerts are not part of these metrics.** The evaluation runs with `extensions=False`. The app's brand-extension alerts, both the soft "Check the suffix" notes and the escalated extension warnings (team decision 2026-10-21), are app-only. Their effect on clean synthetic pages is reported separately in `results/app_revision_alert_check.md`.

### Results (perfect text = printed lines without OCR, all 1000 pages; PaddleOCR = 100 benchmark pages)

| Metric | Perfect text | PaddleOCR | Tesseract | EasyOCR |
|---|---|---|---|---|
| Partner alerts per page, before → after | 13.1 → **1.12** | 12.1 → 1.17 | 8.6 → 0.84 | 7.7 → 0.76 |
| Pages without a known Indian LASA brand that get any alert, before → after | 99.6% → **36.2%** | 100% → 31.2% | 60.4% → 16.7% | 75.0% → 12.5% |
| Known-pair recall, model only, before (all partners) | 0.325 | 0.314 | 0.257 | 0.229 |
| Known-pair recall, model only, after (Critical, max 2) | **0.027** | 0.029 | 0.014 | 0.014 |
| Known-pair recall with the known-confusion list | 1.000 | 1.000 | 0.771 | 0.657 |
| Indian known-pair alert precision | 1.000 | 1.000 | 1.000 | 1.000 |

Expected alerts: 625 on perfect text, 70 on the benchmark.

**Key finding:** under strict alert rules, the verified known-pair list provides most of the alert recall. With the list, recall on the known Indian pairs is 1.000 (lookup). With the model alone it is 0.027 (Critical, max 2) and 0.325 even with every partner shown. In the prescription checker, the model mainly adds a small number of extra "possible confusion" warnings. Its main value is in the **market audit** (RQ1/RQ4) and **regulator screening** of proposed names, where no published list exists to look up.

What the numbers mean:
- **The recall with the list (1.000) measures lookup, not discovery.** The synthetic pages were generated from that same list, so this number only shows that the printed brand is read and its listed partner found. It says nothing about finding new confusions. With OCR, it drops exactly where brand reading fails (Tesseract and EasyOCR on hard pages).
- **The model alone rarely catches the known Indian pairs.** Before the change, model partners included 33% of the expected partners. With only Critical partners, at most 2 per medicine, that falls to 3%: the filter removes every partner that is not Critical tier or ranks below the top 2. This is consistent with the weak transfer in Phase 4 (RQ2). In the app, known pairs are covered by the list, while model alerts are a low-volume "possible confusion" signal.
- **The remaining 36.2% of "no known LASA" pages** with an alert break down as: a possible-confusion (Critical) partner on 27.2% of pages, a same-name warning on 12.8% (8.8% with nothing else), and an ISMP known pair on 0.4%. These pages contain only brands outside the Indian lists, so this is an upper bound on false alarms, not a false-alarm rate.
- 19 generator label entries (1 on the benchmark) were skipped in the evaluation: for a pair inside one brand (e.g. Aamin / Aamin-A), the label lists both sides as partners, including the printed brand itself. The pair with one name for both sides (P03, AC-2 / Ac2) is counted, and is satisfied by a same-name warning.

### Context disambiguation (120 cases, perfect text)

Each case is scored as written (the written brand should be judged more likely) and swapped (as if the partner had been printed with the same clue). Always trusting the printed name would score 50%. The weights are fixed (`rx/alerts.py`) and were not changed. A tie (likelihood exactly 0.5) is shown to the user as "Uncertain: both are possible, confirm with your pharmacist" and reported as flagged uncertain.

| Clue | Cases | Written correct | Swapped correct | Swapped flagged uncertain | Swapped wrong |
|---|---|---|---|---|---|
| strength | 101 | 101 | 96 | 3 | 2 |
| form | 19 | 19 | 2 | 13 | 4 |
| **all** | 120 | **100%** | **81.7%** | **13.3%** | **5.0%** |

Overall: 90.8% correct, 6.7% flagged uncertain, 2.5% wrong. On the benchmark pages, PaddleOCR gives 94.4% / 5.6% / 0%; Tesseract 77.8% / 0% / 22.2% (hard pages unread).

- Form clues mostly end in ties, because a form clue weighs the same as the prior trust in the printed name. These ties are now shown as "Uncertain" rather than counted as wrong.
- 5 of the 6 swapped "wrong" cases come from the co-prescribed-class clue (the other medicines share the printed brand's class), which outweighs the remaining evidence.
- **Zyrop / Zyrof (rx_0169):** the generator chose this as a strength case using marketed products only. The checker also knows discontinued products, and 2000 IU exists for both brands, so the clue cannot discriminate. The label is kept as generated.

## 4. Tests

`tests/test_rx.py`: 12 tests (generator, degradation, line trimming with word boundaries, OCR-error matching, form and strength normalization, context in both directions, known/possible split with the 2-partner cap, extension pairs inside one stem, alert wording, uncertain ties, no switch/stop wording). Full suite: 129 tests pass.

## 5. Limitations

- Synthetic, printed prescriptions only; handwriting is future work. Real-prescription results come in Phase 6.
- The known-pair recall with the list is a lookup measure, not a measure of discovering new confusions.
- With the Critical-only filter, model alerts rarely include the known Indian partners (recall 0.03).
- The context weights are heuristics (not learned). Form clues alone cannot override the printed name (shown as uncertain).
- PaddleOCR costs about 20 s per image on this laptop's CPU and needs a separate Python 3.12 environment.
- Strip check not done yet.

## 6. Team decisions at review (2026-10-19)

1. OCR: PaddleOCR is the default in the local app, and Tesseract is the fast fallback (selectable in the app). Phase 7 checks whether PaddleOCR fits within Streamlit Community Cloud's limits. If not, the deployed app uses Tesseract and says so clearly. The Python 3.12 environment stays documented in the README.
2. Strip check: postponed until the Phase 7 app works; otherwise it moves to future work.
3. The model-alert cutoff and tiers stay as configured until the Phase 6 pharmacist ratings arrive.
