# Mid-semester Review 1: summary (Phases 1–4)

> **Update 2026-10-23:** the high-alert matching fix (`results/data_issues.md` rows 49–50: opioid combinations, paracetamol/acetaminophen spelling) changed some numbers quoted below. Current values and a before/after table: `results/paper/methods_notes.md` section 6a and `results/paper/results_summary.md`. This record is otherwise kept as written.

Short summary for the review. Details are in the linked reports. Decision support and research only.

## Data (Phase 1)

- **A-Z Medicine Dataset of India** (main brand table), the 250k dataset (therapeutic classes) and mohneesh7 (full compositions): `results/phase1_data_profile.md`.
- **ISMP Confused Drug Names:** 536 pairs after removing duplicates. **ISMP High-Alert (acute care):** 39 items.
- **Indian ground truth:** 199 pairs from 5 published sources; **161** are in the Indian name test set.
  - The team completed the quick confirmation sheet: 30 brands exist only outside Kaggle, and 19 are listed as brand-name reuse.
  - See `results/phase1_ground_truth_report.md` and `results/data_issues.md`.

## Cleaning and candidate pairs (Phase 2)

- Each product name is split into stem, variant, strength and form. The 30-sample parse audit passed 29/30.
- There are **123,272** brand stems.
- **27,581** stems are brand extensions where the same company sells different drugs under one brand name. The 30-sample audit confirmed 29/30 (`results/phase2_extension_audit.md`).
- Blocking produced **9.59M** candidate pairs. Blocking recall on the Indian ground truth is **84.1%** (90/107), below the 90% target; the team accepted this as an audit limitation.

## Features (Phase 3)

- 32 features per pair, in four groups: spelling, sound, Indian-accent normalisation and handwriting look-alike, plus the variant flags.
- Composition labels (not used as model inputs): 11,392 products are on the high-alert list.

## Baselines and models (Phase 4, RQ2/RQ3)

The main RQ2 result is how well each scorer ranks the true partner of each of the 161 Indian test pairs among that brand's similar catalogue names (MRR). The table shows all 161 pairs; the 95% bootstrap intervals are in `results/rq2_revision_report.md`.

| Scorer | MRR | Recall@10 |
|---|---|---|
| Levenshtein | 0.183 | 0.469 |
| Jaro-Winkler | 0.201 | 0.481 |
| FDA-style average (spelling + phonetic) | 0.250 | 0.571 |
| LightGBM, first run (ISMP positives only) | 0.129 | 0.295 |
| LightGBM, experiment A (ISMP-only negatives, monotone) | 0.268 | 0.578 |
| **LightGBM, experiment B (leave-one-source-out, with Indian positives)** | **0.283** | 0.537 |

- **Transfer:** the first model did not transfer from US ISMP names to Indian names, and ranked below the baselines. Experiments A and B were pre-declared after that result (`results/rq2_revision_plan.md`).
- **B against the baselines:** B LightGBM beats Levenshtein and Jaro-Winkler (bootstrap intervals above 0). It is ahead of the FDA-style average, but that difference is not conclusive (+0.033, 95% CI −0.011 to 0.076).
- **RQ3:** the Indian-accent features did **not** improve ranking in any run, including on the subset of pairs whose names the normalisation changes. Differences are −0.02 to +0.01 MRR, and no interval excludes 0.
- **SHAP:** prefix, suffix and edge-match features dominate. Length/edge features carry about 37% of the importance, which is a possible name-style shortcut. See `results/rq2_report.md`.

## Market audit (RQ1, RQ4)

Full results: `results/audit_report.md`. Main tables cover brand-name pairs; generic-chain products are reported separately.

- **Tiers** at the declared threshold: 284,512 Critical, 2,683,432 High, 1,171,564 Moderate.
- **Strict cut-off (0.9):** 138,395 confusable brand-name pairs contain different drugs; 7,760 of them involve a high-alert drug. The threshold curve is in `results/figures/rq1_threshold_curve.png`.
- **Brand extensions with different drugs:** 27,581 stems (strict count). This relates to CDSCO's 2026 brand-extension consultation.
- **Cross-company name collisions:** 2,187 brand names.
- **Top 25:** illustrative examples only, because their order is unstable.

RQ2/RQ3 wording and the RQ3 hypothesis are in `results/phase4_discussion.md`.
