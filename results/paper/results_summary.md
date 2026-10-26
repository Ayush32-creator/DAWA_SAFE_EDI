# Results summary per research question (Phase 8 material)

Key numbers with their sources. Agreed wording from team reviews is marked **(agreed)**. Tables and figures are in `results/paper/` (see its README). Synthetic and real results are kept separate. Phase 6 pharmacist results come from a single rater so far. RQ1/RQ4 and Phase 5 alert numbers include the 2026-10-23 high-alert matching fix (opioid combinations, paracetamol spelling; `methods_notes.md` section 6a, before/after table there).

## How to frame the contributions (team decision 2026-10-24)

The contributions are (1) the first market-wide audit of LASA brand names in India (RQ1), (2) a clinical danger-weighted ranking of the confusable pairs (RQ4), and (3) the open screening tool (prescription checker, regulator mode, same-name and brand-extension warnings). The learned similarity model is **not** claimed to beat the FDA-style baseline (see RQ2).

## RQ1: Scale

How many LASA brand pairs with *different compositions* exist in the Indian market, and in which therapeutic areas?

- **Headline (strict cut-off 0.9; lead with this, agreed):** **138,373** confusable brand-name pairs contain different drugs, and **9,454** of them involve a high-alert drug (Critical). Source: `results/audit_report.md`.
- **At the declared threshold (0.342):** 334,944 Critical, 2,642,435 High and 1,161,505 Moderate pairs, which is 48% of the 9.59M candidates. The count falls steeply as the threshold rises (`fig_rq1_threshold_curve`), so the tiers show where the danger lies, not a precise prevalence.
  - Counts at other cut-offs (different compositions): 0.5: 2,656,123; 0.7: 774,615; 0.9: 138,373 (`results/rq1_cutoff_sensitivity.csv`).
- **Critical split (team request):** 317,640 Critical pairs have different ingredients, and 17,304 have the same ingredients at a different dose (a strength mix-up of a high-alert drug). At 0.9 the split is 8,012 and 1,442 (`tab_rq1_tiers`).
- **Therapeutic areas** (pairs touching a class, declared threshold): anti-infectives 1,209,051; gastrointestinal 895,285; pain/analgesics 834,576; respiratory 628,166. 672,410 pairs touch a product with an unknown class (`results/rq1_by_therapeutic_class.csv`, `fig_rq1_classes`).
- **Brand extensions:** **27,579** brand stems (one manufacturer, strict count) sell different drugs under variants of the same brand name (30-sample audit: 29/30 confirmed). This relates directly to CDSCO's 2026 brand-extension consultation **(agreed)**.
- **Same name, different drugs:** **2,186** brand names are used by different companies for drugs that share no ingredient. Name similarity cannot detect these; a lookup is needed.
- Generic-named products (generic chains) are reported separately: 4,090 Critical pairs at the declared threshold.

## RQ2: Method

Does a learned multi-signal model beat single measures?

- **Plain statement (team decision 2026-10-24):** the audit model ranks confusable pairs **about as well as the FDA-style baseline, not better**.
  - On the Indian test pairs: MRR 0.283 vs 0.250, difference not conclusive (−0.011 to +0.076).
  - Against the pharmacist (single rater): ROC-AUC 0.788 [0.725, 0.852] vs 0.818 [0.753, 0.877], overlapping intervals.
  - Post-hoc, counting only scores 4–5 as confusable: 0.874 vs 0.873.
- **Agreed wording:** the learned model is *competitive with the best baseline, but only when it is trained with Indian pairs*.
- MRR on 161 Indian pairs (`tab_rq2_ranking`, `fig_rq2_mrr`):
  - Levenshtein 0.183
  - Jaro-Winkler 0.201
  - FDA-style average **0.250** (0.209–0.292)
  - LightGBM trained on ISMP only (first run) 0.129
  - Experiment A 0.268
  - **Experiment B (leave-one-source-out) 0.283 (0.235–0.336)**; Recall@10 0.537
- **Transfer:** trained on international ISMP pairs alone, the model did not transfer to Indian names (0.129 < 0.250). Experiments A and B were pre-declared *after* this result and run once each.
- **B vs baselines** (paired bootstrap, `tab_rq2_paired`): +0.100 vs Levenshtein (CI 0.051–0.152) and +0.082 vs Jaro-Winkler (0.032–0.133). The +0.033 vs the FDA-style average is **not conclusive** (−0.011 to +0.076).
- In-domain (ISMP cross-validation): LightGBM ROC-AUC 0.883 vs 0.790 for the FDA-style average (`results/phase4_cv_report.md`).
- **Shortcut check:** length/edge features carry about 37% of the SHAP importance on the Indian test set for the first-run model, and 63% for the audit model on 50,000 market candidate pairs (`results/rq2_audit_shap.md`). The style probe gives AUC 0.72 on random negatives (`results/rq2_report.md`, `results/phase4_cv_report.md`).
- **Audit-model SHAP** (`fig_rq2_shap`): top features ind_prefix, prefix, ind_nysiis_sim, suffix, len_diff. The Indian-accent group has 52% of mean |SHAP|, but this does **not** contradict RQ3: each `ind_*` feature nearly duplicates its plain version, and the ablation shows no gain from them.

## RQ3: Indian context

- **Agreed wording: negative result.** The 14 Indian-accent features did not improve ranking in any run (first, A, B), neither on all 161 pairs nor on the 104 pairs the normaliser changes. Paired MRR differences range from −0.026 to +0.007, and no 95% interval excludes 0 in favour of the Indian features (`tab_rq3_ablation`, `fig_rq3_ablation`).
- **Hypothesis only (agreed):** most published Indian pairs may be written or handwriting confusions, leaving little for pronunciation rules to act on. This is untested.

## RQ4: Danger

Which drug classes and confusion types give the highest-risk pairs?

- **Highest mean risk by class** (≥ 500 pair sides): anti-neoplastics 0.534, anti-diabetics 0.508, blood-related 0.452 (`tab_rq4_classes`).
- **ISMP items behind Critical pairs** (pair sides): sulfonylurea hypoglycaemics 135,195; chemotherapeutic agents 107,151; opioids 78,778 (20,660 before the matching fix); anticoagulants 10,673 (`results/rq4_critical_high_alert_items.csv`).
- **Confusion types** (declared threshold, `tab_rq4_types`):

  | Type | Confusable | Critical + High |
  |---|---|---|
  | Different stems, same company | 65,855 | **80.4%** |
  | Different stems, different companies | 4,399,291 | 65.8% |
  | Brand extensions | 111,573 | 27.7% |
  | Strength variants (same ingredients, different dose) | 376,241 | 4.6%; all their Critical pairs (17,304) are high-alert drugs |

- **The top 25 are illustrative only (agreed):** the order is unstable, and the runner-up scorer shares 0/25 of the pairs.

## Prescription pipeline (Phase 5; synthetic printed prescriptions only)

- **OCR** (100 images, `tab_p5_ocr`, `fig_p5_ocr`):
  - **PaddleOCR brand match 1.00 / 1.00 / 0.980 (hard) / 0.993 (all)**; stem + variant 0.982; 20.4 s per image on CPU; no false matches.
  - Tesseract 1.00 / 0.959 / 0.101 / 0.678 (1.0 s per image).
  - EasyOCR 0.816 / 0.752 / 0.154 / 0.568.
- **Alerts** (`tab_p5_alerts`):
  - The team policy cuts alerts per page from 13.1 to 1.23 (printed text).
  - Pages without a known Indian LASA brand that still get an alert drop from 99.6% to 40.8%, an upper bound on false alarms.
  - Known-pair recall with the list is 1.000, but this is lookup, not discovery. With the model only (Critical, at most 2) it is 0.027, and 0.325 with every partner shown.
  - Known-pair precision is 1.000.
- **Key finding:** in the prescription checker, the verified known-pair list provides most of the alert recall. The model's main value is in the market audit and in regulator screening, where no list exists.
- **Disambiguation** (120 cases, `tab_p5_disamb`): 90.8% correct, 6.7% flagged uncertain and 2.5% wrong over both directions. Always trusting the printed name would score 50%.
- **App alert burden** (clean pages, `tab_app_alert_burden`): pages with at least one warning are 96.7% when every brand-extension alert counts, 79.3% when extensions are "Check the suffix" notes (app), and 71.3% with no extension alerts (Phase 5 policy). Extension alerts are not part of the Phase 5 metrics.

## Validation (Phase 6)

- Pharmacist ratings (200 pairs), **single rater** (one licensed pharmacist; `results/phase6/pharmacist_rating_report.md`, `tab_pharmacist`). Final: no second rater (team decision 2026-10-26), so there is no inter-rater agreement (Fleiss' kappa) or majority vote.
  - 72.5% of pairs rated confusable: 98.2% of the high-score stratum, 72.7% medium, 52.7% low, 62.9% Critical.
  - Ranking: audit model ROC-AUC 0.788 [0.725, 0.852]. The runner-up (FDA-style average) is 0.818 [0.753, 0.877]: slightly higher, with overlapping intervals.
  - At the audit threshold 0.342: precision 0.777, recall 0.841, F1 0.808 (157 of 200 flagged).
  - At the app threshold 0.9: precision 0.982, recall 0.379.
  - At 0.342 there are 35 false positives and 23 false negatives (`pharmacist_rating_errors.csv`; reasons for the team).
    - **Names that rhyme but start with different letters** make up 13 of the 23 false negatives (e.g. Anticold / Citigold, Vartil / Radtil, Flutuf / Uratuf). The model's features weight the start of the name heavily, so it scores these low. Suffix/rhyme features are future work.
  - **Post-hoc sensitivity** (only scores 4–5 = confusable; decided after seeing the ratings, reported next to the main result):
    - 35.5% of pairs confusable.
    - Audit model ROC-AUC 0.874 [0.812, 0.926], FDA-style 0.873.
    - At 0.342: precision 0.427, recall 0.944. At 0.9: precision 0.821, recall 0.648.
    - The rater confirmed a conservative criterion: "Yes" whenever confusion was plausible, even if unlikely; scores 4–5 = likely to cause confusion in practice, 3 = sometimes, 2 = unlikely. This supports the 4–5 sensitivity analysis, which stays post hoc (`methods_notes.md` section 8).
  - App alert cutoff stays at 0.9 (precision 0.982 vs the pharmacist). Final cutoff for this project; it rests on a single rater (`methods_notes.md` section 8).
  - Stratified sample, so these values are not market-wide rates.
- Real printed prescriptions (n = 39, 207 medicine lines; `results/phase6/real_rx_metrics.md`, `tab_real_rx`). Never pooled with synthetic results. 95% CIs bootstrap over prescriptions.
  - Catalogue coverage: 72.9% of medicine lines name a brand in the about-2022 catalogue.
  - PaddleOCR reads brand names well (character accuracy 0.980 [0.965, 0.993]). Brand match on in-catalogue lines is only 0.722 [0.603, 0.823] (stem) and 0.656 [0.541, 0.755] (stem + variant), against 0.993 / 0.982 on synthetic pages.
    - Of 42 misses, 27 are lines the line rules do not recognise (layouts not in the synthetic templates, e.g. the form word after the name, "TAB." joined to the name), 11 are read but not matched, and 4 are not read.
  - Tesseract: character accuracy 0.881, brand match 0.391 (stem) and 0.205 (stem + variant).
  - False matches: PaddleOCR gives 1.18 false matches per page (synthetic 0). 20% of its alerts (49 alerts) are on a falsely matched brand.
  - Known-pair alerts: recall with the list 0.765 (13 of 17 expected), model only 0.000; precision 0.929 (13 of 14).
  - Labels: AI-drafted. The 32 low-confidence rows were verified by one team member, and a 30-row random spot-check was 30/30 correct.
  - Version 2 line rules, **after error analysis (optimistic)**, on the same 39 (`results/phase6/real_rx_v2_optimistic_metrics.md`):
    - PaddleOCR brand match 0.934 [0.888, 0.970] (stem) and 0.894 (stem + variant); known-pair alert recall with the list 1.000 (17 of 17).
    - Wrong matches also rise, from 1.18 to 1.36 per page.
    - Tesseract brand match 0.497.
    - Version 1 stays the main result.
  - **Fresh printed test set: a small independent check of the final app** (n = 16: 11 prescriptions, 5 pharmacy/hospital bills; 83 label lines, 69 medicine; `results/phase6/real_rx_fresh_metrics.md`, `tab_real_rx`, `tab_real_rx_fresh`). Collected after the app was frozen (commit 12b42d5), plan written before the run, run once, nothing fixed. 95% CIs over 13 clusters (two same-patient groups resampled together).
    - Catalogue coverage 81.2% (56 of 69 medicine lines).
    - PaddleOCR (main): character accuracy 0.992; brand match 0.821 [0.709, 1.000] (stem) and 0.786 [0.667, 0.966] (stem + variant). This lies between v1 (0.722, main) and v2 (0.934, optimistic) on the 39, so the v2 rules carry over partly to unseen pages, and the v2 number on the 39 is indeed optimistic. The intervals overlap both.
    - PaddleOCR wrong matches 0.56 per page (v1 on the 39: 1.18). Alerts 0.50 per page, none on a wrong match (8 alerts). With the brand-extension "Check the suffix" notes the app shows, 4.6 items per page.
    - By document type (PaddleOCR, stem): prescriptions 0.879 [0.786, 1.000] (33 lines), bills 0.739 [0.526, 1.000] (23 lines). Of the 10 misses, 9 are lines the line rules do not recognise, 6 of them on bills (quantity-prefixed rows such as "15xTAB …", "1x30 CA BUDAMATE 200 TRANS…").
    - Tesseract: character accuracy 0.856, brand match 0.482 (stem) and 0.411 (stem + variant).
    - Only one known-confusion pair occurred (found by PaddleOCR, missed by Tesseract), so known-pair alert recall is not informative here.
  - Handwritten prescriptions were not evaluated (planned set cancelled, team decision 2026-10-27); handwriting is future work.
  - **Qualitative observation (not verified; app testing, 2026-10-25).** In rx_028 the printed brand "Mex" has the printed composition gliclazide + metformin. Our 2022 data lists "Mex" as mebendazole. This may be the same brand name used for different drugs, or a product that has changed. The products were not checked against current sources. The app flags the case with its neutral "composition differs" note.
- Alert cutoff for "possible confusion": 0.9, set before the study and kept after the single-rater check (precision 0.982).
