# Synthetic prescriptions: check of the app's composition-line rule (2026-10-25)

App improvement only; not a reported result. The rule attaches ingredient lines printed under a brand to that medicine instead of matching them as brands (`dawasafe.rx.match.BrandMatcher.composition_lines`).

The Phase 5 evaluation was re-run with this rule switched on:

    python scripts/phase5_ocr_eval.py --out results/phase5_v2_compositions --compositions
    python scripts/phase5_rx_eval.py  --out results/phase5_v2_compositions --compositions

All four output files were byte-identical to the version 2 files in `results/phase5_v2/`: `phase5_ocr_comparison.csv`, `phase5_ocr_per_image.csv`, `phase5_rx_metrics.csv` and `phase5_rx_per_page.csv`. So nothing got worse. The synthetic pages print no compositions, so the rule never fires on them. The duplicate output files were removed.

The reported results are unchanged:
- Phase 5: `results/phase5_*`, version 1.
- Real prescriptions: `results/phase6/real_rx_metrics.*` (v1, main) and `real_rx_v2_optimistic_metrics.*` (v2, optimistic).

The evaluation scripts keep the rule off by default.

Re-checked on 2026-10-25 after the rule was made tolerant of OCR errors. A composition line is now also attached when its ingredient words are an OCR misreading of the ingredients of the brand on the line above (`own_match`: rapidfuzz ratio of at least 80 on the plain or OCR-folded spelling, e.g. "CONNARITINE(75 MG)" under Stugeron Forte). The output was again byte-identical to version 2.
