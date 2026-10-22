# Phase 4: agreed wording for RQ2/RQ3 and discussion notes (team decision, 2026-10-18)

> **Update 2026-10-23:** the high-alert matching fix (`results/data_issues.md` rows 49–50: opioid combinations, paracetamol/acetaminophen spelling) changed some numbers quoted below. Current values and a before/after table: `results/paper/methods_notes.md` section 6a and `results/paper/results_summary.md`. This record is otherwise kept as written.

Material for the paper's Results and Discussion sections. The team writes the paper itself; the numbers below come from `results/rq2_revision_report.md`.

## RQ2 (method)

**Agreed wording:** the learned model is *competitive with the best baseline, but only when it is trained with Indian pairs*.

- **Trained on international ISMP positives only, it did not transfer to Indian names.** The original run reached MRR 0.129, against 0.250 for the FDA-style average.
  - Diagnosis: there were no Indian positives in training, so the Indian negatives taught the model that "Indian-catalogue-looking pairs are not confused". The style probe AUC was 0.72 on random negatives.
- Two experiments were pre-declared after seeing that result (`results/rq2_revision_plan.md`), and each was run once.
  - **A** (ISMP-only negatives, monotone LightGBM): MRR 0.268.
  - **B** (leave-one-source-out, with Indian positives from the other sources): MRR **0.283**.
- **B against the baselines:**
  - B LightGBM beats Levenshtein (+0.100) and Jaro-Winkler (+0.082); in both cases the 95% bootstrap interval lies above 0.
  - Against the FDA-style average (+0.033, CI −0.011 to +0.076) the difference is not conclusive.

## RQ3 (Indian context)

**Agreed wording: negative result.** The 14 Indian-accent features did not improve ranking in any run (original, A or B).

- This holds on all 161 pairs and on the 104 pairs where `indian_normalize()` changes at least one name.
- The paired MRR differences range from −0.026 to +0.007, and no 95% interval excludes 0 in favour of the Indian features.

**Hypothesis, not a finding.** Most Indian test pairs may come from sources that document *written or handwriting* confusion. If so, pronunciation-based normalisation would have little to act on. Context from the ground-truth `confusion_type` column:

| Pairs | `confusion_type` | Source |
|---|---|---|
| 55 | "Look-alike/sound-alike trade names (from 5,472 prescriptions)" | Paramathma 2015 |
| 29 | "Look-alike/sound-alike, different drug" | Wal 2010 |
| 27 | "Look-alike names / different manufacturers" | Medindia 2016 |
| 30 | "Sound-alike list" | Hospital list |
| 9 | "Look-alike list" | Hospital list |

These labels do not by themselves say whether a confusion came from writing or from speech. Testing the hypothesis would need the source papers' descriptions (a team task) and an RQ3 breakdown by source type. Neither has been done.

## RQ1/RQ4 key findings (see `results/audit_report.md`)

- **Lead with the tier counts and the strict-cut-off count, not the raw count at the declared threshold.**
  - At 0.9: 138,395 brand-name pairs are confusable and contain different drugs; 7,760 of them involve a high-alert drug.
  - The threshold curve is in `results/figures/rq1_threshold_curve.png`.
- **Brand extensions:** 27,581 brand stems sell different drugs under variants of one brand name. This is a strict count, one manufacturer per stem; the 30-sample audit confirmed 29/30. It relates directly to CDSCO's 2026 consultation on brand-name extensions.
- **Cross-company name collisions:** 2,187 brand names are used by different companies for unrelated drugs. Name similarity cannot detect these, so a same-name lookup is needed.
- **The top-25 list is illustrative only.** Its order is unstable: the runner-up scorer shares 0/25 of the pairs.
- **Generic-chain products** (DavaIndia, Genericart, StayHappi, Danavish) are reported in a separate section of the audit.
