# Synthetic prescriptions: check of the app's composition-line rule (2026-10-25)

App improvement only; not a reported result. The rule attaches ingredient lines printed under a brand to that medicine instead of matching them as brands (`dawasafe.rx.match.BrandMatcher.composition_lines`).

The Phase 5 evaluation was re-run with this rule switched on:

    python scripts/phase5_ocr_eval.py --out results/phase5_v2_compositions --app-rules
    python scripts/phase5_rx_eval.py  --out results/phase5_v2_compositions --app-rules

All four output files were byte-identical to the version 2 files in `results/phase5_v2/`: `phase5_ocr_comparison.csv`, `phase5_ocr_per_image.csv`, `phase5_rx_metrics.csv` and `phase5_rx_per_page.csv`. So nothing got worse. The synthetic pages print no compositions, so the rule never fires on them. The duplicate output files were removed.

The reported results are unchanged:
- Phase 5: `results/phase5_*`, version 1.
- Real prescriptions: `results/phase6/real_rx_metrics.*` (v1, main) and `real_rx_v2_optimistic_metrics.*` (v2, optimistic).

The evaluation scripts keep the rule off by default.

Re-checked on 2026-10-25 after the rule was made tolerant of OCR errors. A composition line is now also attached when its ingredient words are an OCR misreading of the ingredients of the brand on the line above (`own_match`: rapidfuzz ratio of at least 80 on the plain or OCR-folded spelling, e.g. "CONNARITINE(75 MG)" under Stugeron Forte). The output was again byte-identical to version 2.

Re-checked again on 2026-10-25 after a re-test with the photo. With OCR boxes, a composition line now belongs to the nearest medicine line above it in the same column, because PaddleOCR returns a table row by row with the dose, timing and duration cells in between. Also in this change:
- "Composition" labels misspelled by OCR are recognised.
- A dosing cell ("1-0-0") is never taken as a dose continuation.
- A known ingredient alone does not continue a composition (a generic medicine line below it stays a medicine).
- A partly read composition (fewer ingredients than our data) is not called different.

The output was again byte-identical to version 2.

Re-checked on 2026-10-25 with the full set of app rules (`--app-rules`: also list markers such as "i)", "iv.", "a)" removed before matching, and brand names of one or two letters matched only when the line is just that brand). The output equals version 2 except for one Tesseract page (rx_0225): one fewer wrong match, so Tesseract extra matches per page go from 0.030 to 0.020 overall and from 0.030 to 0.000 on medium. A first version of the short-name rule missed real catalogue brands written with numbers ("Tab. A 3 100 mg/500 mg", "Tab. XL 80 4 mg/10 mg"). The check caught this, and the rule now compares letters only. Nothing is worse.

Re-checked on 2026-10-26 after the bill-quantity rule (post-evaluation app change: "15xTAB NEBICARD H", "1X30 CA BUDAMATE 200", a quantity cell joined to the product cell in the same row). Same commands; the output equals the previous app-rules run: version 2 except Tesseract page rx_0225 (one fewer wrong match). The synthetic pages have no quantity column, so the rule changes nothing there. The output files were not kept.
