# Limitations and future work (Phase 8 material)

For the paper's Limitations and Future Work sections. Every item points to the result file where it is documented. The team writes the paper; this is source material.

## Limitations

### Data

1. **Catalogue age.** The A-Z Medicine Dataset of India dates from about 2022. Brands launched or withdrawn since then are missing or still listed (`results/phase1_data_profile.md`). The audit counts describe that catalogue, not today's market.
2. **Old and heterogeneous ground truth.** The Indian pairs come from five published sources from 2010 to 2024 (Wal 2010, Paramathma 2015, Medindia 2016, a hospital list, Lancet 2024). Some brands are withdrawn, some source rows contain errors (kept as published and corrected in separate columns), and the sources differ in how a "confusion" was defined (`results/phase1_ground_truth_report.md`, `results/data_issues.md`).
3. **Small test set.** 161 Indian test pairs (107 evaluable for blocking recall). Confidence intervals are wide, for example B LightGBM MRR 0.283 (0.235–0.336), and the advantage over the FDA-style average is not conclusive (`results/rq2_revision_report.md`).
4. **Brands not in the catalogue.** Of the 161 test pairs, 54 cannot be evaluated for blocking recall. In 26 a brand was not found in A-Z, in 23 a brand exists only outside the Kaggle data (team note), and 5 have other reasons (`results/phase2_blocking_report.md`). 8 brand-name reuse cases plus Perinorm/Misoprost are unconfirmed (accepted at the Phase 3 review).
5. **Mostly US training positives.** The ISMP list is mostly US names. The first model trained on it alone did not transfer to Indian names (MRR 0.129 vs 0.250 for the FDA-style average). The final scorer needed Indian positives from the other sources (leave-one-source-out).
6. **Composition data quality.** A-Z truncates compositions at two ingredients (671 extended from mohneesh7), and some products have wrong or missing ingredients (e.g. Telma MCT ER without telmisartan, `results/data_issues.md` row 48). Danger tiers inherit these errors.
7. **High-alert mapping is partial.** Age-specific, epidural/intrathecal, concentration-threshold and some solution items of the ISMP list cannot be read from a brand name (`src/dawasafe/risk/high_alert.py`). Only the acute-care list was used (team decision). Class items without example drug names are matched through the 250k action class, which is missing for combination products. For opioids this was fixed with an ingredient list taken from the 250k classes (`results/data_issues.md` row 49, fixed 2026-10-23). Other class items rely on their ISMP examples and action-class patterns and have not been checked for the same gap.

### Method

8. **Blocking recall 84.1%** (90/107), below the 90% target. Pairs missed by blocking cannot be found by the audit (`results/phase2_blocking_report.md`). Accepted by the team as an audit limitation.
9. **Indian-accent rules (RQ3) gave no gain.** The rules model common Indian English merges (w/v, z/j, ph/f, sh/s, th/t, vowel length). They do not model regional accents or regional languages. The hypothesis that most published Indian pairs are written or handwriting confusions is untested (`results/phase4_discussion.md`).
10. **Possible length/style shortcut.** Length and edge (prefix/suffix) features carry about 37% of the SHAP importance for the first-run model on the Indian test set (`results/rq2_report.md`) and 63% for the audit model on market candidate pairs (`results/rq2_audit_shap.md`).
11. **Threshold choice.** The declared threshold (0.342, out-of-fold max-F1 on a positive-rich training set) flags 48% of candidate pairs. The paper should lead with the strict cut-off (0.9) and the tier counts. The top-25 list is illustrative only: its order is unstable, and the runner-up scorer shares 0/25 of the pairs (`results/audit_report.md`).
12. **Danger weights are expert-set, not learned** (`config/danger.json`, fixed before the audit). A different dose of the same ingredients counts as "different composition", so strength variants of a high-alert drug are Critical (e.g. Medzol 1 mg / Midzol 5/10 mg, both midazolam). The Critical tier is reported split into different ingredients vs dose only (`results/rq4_critical_split.csv`).
13. **Generic-named products** (generic chains such as DavaIndia and Genericart, and plain generic names) are reported separately. Their confusions are generic-name confusions, not brand-name confusions.

### Prescription pipeline and app

14. **Synthetic, printed prescriptions only.** OCR and alert metrics come from 1000 generated pages (100 for the OCR benchmark). The synthetic "hard" level may not match real phone photos. Real prescriptions (Phase 6) are reported separately and never pooled with synthetic results. The real set is small (39 printed prescriptions). Its confidence intervals resample prescriptions, not lines, but some prescriptions are repeat visits of the same patient, so even prescriptions are not fully independent and the intervals may be too narrow.
15. **Handwriting is not supported.** Printed prescriptions, e-prescriptions and pharmacy bills only.
16. **Known-pair recall with the list (1.000) is lookup, not discovery.** The synthetic pages were generated from that list. With the model alone, under the strict alert policy (Critical only, at most 2 per medicine), recall on the known Indian pairs is 0.027 (`results/phase5_summary.md`).
17. **False-alarm rate unknown.** Pages without a known Indian LASA brand still get alerts (40.8% of pages under the team policy, printed text). This is an upper bound on false alarms, not a false-alarm rate. The final alert cutoff waits for the pharmacist ratings.
18. **Alert burden of brand extensions.** In the app, extensions are soft "Check the suffix" notes unless escalated. Even so, 79.3% of clean synthetic pages show at least one warning, compared with 96.7% when every extension alert counts (`results/phase7_alert_burden.csv`). The class-difference rule causes most escalations: across the alert index, 11,195 of 13,738 escalated brand-extension pairs are escalated by class and 2,543 by a high-alert drug (counted 2026-10-23; the page-level count of 151 of 172 in `results/app_revision_alert_check.md` predates the high-alert fix). The team kept the class rule (2026-10-23). When the two units have different main manufacturers, the alert is labelled "Similar name, different company" instead of "Brand extension" (wording only): 5,661 of the 13,738 escalated pairs (4,894 class, 767 high-alert; `results/phase8/extension_escalation_counts.csv`).
19. **Escalation uses broad product-level class labels.** The class rule compares the 250k therapeutic class of each product, not of the drug that the suffix adds. Some combinations are escalated because of how the product is filed, not because the added drug changes the type of medicine: for example ofloxacin + ornidazole (filed under GI) versus plain ofloxacin (anti-infectives). In a random sample of 15 class-rule escalations, 4 were of this fluoroquinolone + ornidazole kind (`results/phase8/ext_class_rule_examples.csv`).
20. **Context weights are heuristics** (not learned). Form clues alone usually end as "Uncertain" (`results/phase5_summary.md`).
21. **Same-name limitation (Medzol / Medzole).** The Lancet 2024 same-name case (Medzol = midazolam or pantoprazole) cannot trigger the same-name warning. The catalogue lists only the midazolam "Medzol"; the pantoprazole product appears as "Medzole", which the app flags as a possible (look-alike) confusion instead. Same-name warnings can only cover products present in the catalogue under the identical name.
22. **Packaging look-alikes excluded.** 10 published pairs are packaging-only (dissimilar names). They are outside the name model.
23. **Strip check not implemented.** Comparing the prescription with a photo of the strip received was postponed and then moved to future work (team decision, Phase 5 review).
24. **Deployment.** PaddleOCR (the most accurate engine, about 20 s per image on CPU) does not fit Streamlit Community Cloud's memory. The deployed app would use Tesseract, which fails on hard images (brand match 0.101). The public version leaves out the ISMP-derived known pairs (licence).
25. **Pharmacist validation pending.** Fleiss' kappa and precision/recall against pharmacist majority votes are not available yet (placeholders in `results/paper/tables/tab_pharmacist.tex`).

## Future work

1. **Strip check:** OCR of the received strip, compared with the prescription, with an alert on LASA-partner swaps (designed in CLAUDE.md, Phase 5c; not built).
2. **Handwritten prescription OCR** (handwriting recognition models; collecting a consented, anonymised handwriting set).
3. **Packaging look-alike detection** from strip and carton images (image similarity), covering the excluded packaging-only pairs.
4. **Regional-language pronunciation rules** and **Devanagari transliteration** of brand names, and an RQ3 analysis split by whether the source reports written or spoken confusion.
5. **Same-name registry:** a regulator-maintained list of identical brand names used for different drugs (Medzol / Medzole-type cases need complete and current product data).
6. **Learning the alert cutoff and danger weights** from the Phase 6 pharmacist ratings and from incident reports, instead of fixed expert weights.
7. **Fresh catalogue data** (current CDSCO/state licensing data) and repeated audits to track new brand extensions, relevant to CDSCO's 2026 consultation.
8. **Integration** with pharmacy and hospital software (dispensing-time checks) and a lightweight OCR model that fits free hosting.
