# Methods notes (Phase 8 material)

Exact counts, steps and settings for the paper's Methods section. Every number is taken from a result file named next to it. The team writes the paper; this is source material, not paper text. Tables and figures: `results/paper/README.md`.

## 1. Data

| Source | Use | Count | File |
|---|---|---|---|
| A-Z Medicine Dataset of India (Kaggle, Shudhanshu Singh), about 2022 | Brand catalogue: name, composition, manufacturer, pack, discontinued flag | 253,973 products, 7,648 manufacturers; 7,905 discontinued (kept, flagged); 5 exact duplicates | `results/phase1_data_profile.md`, `results/phase2_cleaning_summary.md` |
| 250k Medicines: Usage, Side Effects and Substitutes (same author) | Therapeutic, action and chemical class; uses | therapeutic class joined for 225,817 products (88.9%) | `results/phase2_cleaning_summary.md` |
| Indian Medicine Data (Kaggle, mohneesh7) | Full compositions where A-Z truncates at 2 ingredients; sub-category | 671 compositions extended; 7,522 products with a sub-category | same |
| ISMP List of Confused Drug Names (June 2024) | Training positives | 536 undirected pairs (listed in both directions, deduplicated; tall-man letters lowercased) | `results/phase1_ground_truth_report.md` |
| ISMP High-Alert Medications, acute care (2024) | Danger (high-alert) | 39 items: 26 classes, 13 specific drugs (acute-care list only, team decision) | same |
| Published Indian LASA pairs (Medindia 2016, Wal 2010, Paramathma 2015, a hospital list, Lancet Regional Health Southeast Asia 2024) | Indian test set | 199 pairs, of which 161 in the name test set | same |
| Synthetic printed prescriptions (generated, seed 42) | Prescription-pipeline test | 1000 pages, 4,499 medicines | `results/phase5_synthetic_summary.md` |
| Real anonymised prescriptions (team) | Real-world check | 39 printed prescriptions, 207 medicine lines (section 8) | `results/phase6/real_rx_metrics.md` |
| Pharmacist ratings (team) | Validation of model scores | 200 pairs, 1 licensed pharmacist so far (single rater) | `results/phase6/` |

ISMP licence: the lists are used for internal research only and are not reproduced in the repository, results or the public app. Raw data are not redistributed.

### Indian test set

Exclusions from the 199 pairs (a pair can have more than one reason): likely US brand 9; packaging only 10 (dissimilar names); strength confusion 14 (kept separately for the prescription checker's strength logic); identical name 5 (kept for the same-name warning: Oceph, Ofloren, Medzol, Flucor, Linamac). Override: P03 (Ac2 / Ac-2, hyphen only, different drugs) kept. Result: **161 pairs** (Paramathma 55, Hospital list 39, Medindia 37, Wal 29, Lancet 1). `different_drug`: Yes 126, Partial 13, Unknown 10, No 9 (the 9 same-drug pairs are also reported as a separate subset). Brands were matched to A-Z by exact, then fuzzy (rapidfuzz) matching, and uncertain matches were reviewed by the team (72 review decisions applied). Source: `results/phase1_ground_truth_report.md`.

## 2. Cleaning (Phase 2)

- **Brand parsing** (`src/dawasafe/data/brand_parser.py`): each product name is split into stem, variant, strength and form. "Augmentin 625 Duo Tablet" becomes stem `augmentin`, variant `duo`, strength `625`, form `tablet`.
  - Variant codes include Plus, Forte, Duo, DSR, DDS, Kid, Junior, short codes of up to 3 characters (D, CV, H, AM, ...) and release suffixes (SR, ER, MR, XR, OD, DT, DS, SF, ...).
  - Hyphenated variant codes are split ("Pan-D"). The stem is lowercase alphanumerics.
  - 30-sample parse audit: 29/30 correct.
- **Compositions:** a sorted, salt-free ingredient set plus separate dose information, with a spelling map for common ingredients and fuzzy matching. 1,714 distinct ingredient names (after merging five A-Z slash spellings of one drug, e.g. "paracetamol/acetaminophen", into their standard names; section 6a).
- **Result:** **123,272 brand stems** and **185,500 stem + variant units**. 36,663 stems have more than one variant, 32,107 have more than one ingredient set, and 2,164 have every product discontinued. Source: `results/phase2_cleaning_summary.md`.
- **Stem/unit profiles** (`src/dawasafe/features/labels.py`): the most common ingredient set among live products (all products if none are live), with its dose string, therapeutic class, action class and ISMP high-alert item.
- **Generic-named products:** stems whose display name contains one of their own ingredient names (generic chains such as DavaIndia and Genericart, and plain generic names) are flagged (`dawasafe.risk.audit_filters.generic_named`) and reported separately in the audit.
- Data-quality issues are logged, not silently fixed: `results/data_issues.md` (52 rows).

## 3. Candidate pairs: blocking (Phase 2)

All stem pairs would be 7.6 billion, so candidates are the union of:
- character 2–3-gram TF-IDF nearest neighbours (k = 25);
- nearest neighbours by Levenshtein, Jaro-Winkler and reversed-string Jaro-Winkler (k = 50);
- the same Metaphone code;
- the same first 3 letters (top 10 per prefix);
- brand extensions (same stem, different variant).

Result: **9,585,945 candidate pairs**: 9,474,332 cross-brand (0.12% of all pairs) and 111,613 extension pairs. **Blocking recall** on the evaluable Indian pairs (both brands confidently in A-Z) is **84.1% (90/107)**, below the 90% target. The team accepted this as a limitation. Source: `results/phase2_blocking_report.md`.

## 4. Similarity features (Phase 3)

32 features per pair, computed on stems. Brand extensions are compared on stem + variant. Source: `results/phase3_features_summary.md`.

- **A. Spelling (9):** normalised Levenshtein, Damerau-Levenshtein, Jaro-Winkler, LCS ratio, bigram and trigram Dice, prefix match length, suffix match length, length difference.
- **B. Sound (5):** Soundex, Metaphone and NYSIIS code equality; edit similarity between Metaphone codes and between NYSIIS codes (jellyfish).
- **C. Indian accent (14):** A and B recomputed after `indian_normalize()` (`src/dawasafe/features/indian.py`). Ordered rules: ph→f, ck→k, sh→s, th→t, ee/ea/ie→i, oo/ou→u, x→ks, q→k, c(e/i/y)→s, c→k, w→v, z→j, final y→i, double letters collapsed. Each rule is documented with the Indian-English pronunciation feature it models.
- **D. Handwriting (1):** weighted edit distance in which confusable letter groups cost 0.4 instead of 1. Single letters: a~o, u~v, n~h, i~l, e~c, g~q, 1~l. Two-for-one: rn~m, cl~d (`src/dawasafe/features/handwriting.py`).
- **Variant (3):** same stem, variant differs, one name is a suffix extension of the other.
- **Composition labels** (never model inputs): same composition / same ingredients, different dose / different ingredients, same class / different class / different ingredients, class unknown; and whether either side is high-alert.

## 5. Confusability model (Phase 4, RQ2/RQ3)

- **Training pairs:** 511 ISMP positives. 536 pairs minus 11 same-name pairs, 10 that reduce to the same stem + variant, and 4 that are Indian test pairs.
- **Negatives:** 1× positives of each type: ISMP random, ISMP hard (nearest ISMP names by Levenshtein), Indian random, Indian hard (blocking candidates). Every negative that touches one of the 319 test-brand stems is excluded. Source: `results/phase4_training_data.md`.
- **Models:** Logistic Regression (standardised, C = 1.0) and LightGBM (400 trees, learning rate 0.03, 15 leaves, min child samples 20, row and column subsampling 0.8, L2 1.0, seed 42). 5-fold stratified group cross-validation (1,317 groups). Source: `src/dawasafe/models/train.py`.
- **Baselines:** Levenshtein, Jaro-Winkler, Soundex match, Metaphone match, Metaphone code similarity, and an FDA-style average of spelling and phonetic scores.
- **Evaluation on the 161 Indian pairs (never used for training or tuning):**
  - Ranking of each brand's true partner among its blocking candidates: MRR with 95% bootstrap CI (2000 resamples) and Recall@1/5/10/20.
  - ROC-AUC and PR-AUC against hard negatives (blocker distractors) and random negatives.
  - Paired bootstrap of per-pair reciprocal rank for model vs baseline and for the ablation.
- **Transfer and revision:**
  - The first model (ISMP positives only) did not transfer (MRR 0.129 vs 0.250 for the FDA-style average).
  - Two experiments were then pre-declared in `results/rq2_revision_plan.md` (committed before running) and each was run once.
    - A: ISMP negatives only, monotone LightGBM.
    - B: leave-one-source-out, where each Indian source is scored by a model trained on ISMP pairs plus the Indian pairs of the *other* sources.
  - This must be reported as a revision made after seeing the first test result.
- **Audit scorer:** chosen by the pre-declared rule (highest pooled leave-one-source-out MRR): **B LightGBM, MRR 0.283**.
  - It was retrained on all ISMP data plus all 161 Indian pairs (2,205 training pairs, 672 positives).
  - Declared threshold **0.342**: the out-of-fold max-F1 threshold.
  - Runner-up for sensitivity: the FDA-style average (logistic calibration, threshold 0.274).
  - Source: `results/rq2_revision_report.md`.
- **RQ3 ablation:** each model retrained without the 14 group-C features. Compared on all 161 pairs and on the 104 pairs whose names the normaliser changes.
- **SHAP (audit model):** global importance of the audit model (B LightGBM) by exact TreeSHAP (LightGBM `pred_contrib`, log-odds), mean |SHAP| over 50,000 random candidate pairs and 50,000 random confusable pairs (seed 42). The Indian test pairs are not used, because the audit model was trained on them. Contributions plus bias reproduce the saved audit scores (max difference 3e-8). Source: `scripts/phase8_audit_shap.py`, `results/rq2_audit_shap.md`; figure `fig_rq2_shap`.
  - Top features: ind_prefix, prefix, ind_nysiis_sim, suffix, len_diff. By group: Indian accent 52%, spelling 35%, sound 10%, variant 3%, handwriting 1%. Length/edge features 63%.
  - **Not evidence for RQ3.** Each `ind_*` feature is a near-copy of its plain version (most names are unchanged by the normaliser), so TreeSHAP credits whichever twin the trees split on. The ablation (retraining without the 14 Indian features) is the test of their value, and it shows no gain.
  - The first-run LightGBM's SHAP (Indian test set, `results/rq2_report.md`) is kept as `fig_rq2_shap_first_run`, labelled as the earlier model; rank correlation with the audit model 0.65.
  - Per-pair explanations in the app use the audit model.

## 6. Danger scoring and market audit (Phase 4, RQ1/RQ4)

- **risk = calibrated confusability × danger.** Weights are fixed in `config/danger.json` before the audit:
  - same composition 0.1 (low);
  - same ingredients, different dose 0.4 (medium);
  - different ingredients, same class 0.6 (medium-high);
  - different ingredients, class unknown 0.7 (team decision; sensitivity 0.4 and 0.8);
  - different class 0.8 (high);
  - either side's composition on the ISMP high-alert list *and the compositions differ* 1.0 (highest).
- **Tiers:** confusable pairs (score ≥ threshold) take the tier of their danger. Critical ≥ 1.0, High ≥ 0.7, Moderate ≥ 0.35, else Low; non-confusable pairs are Low.
- **The one sentence for the Critical tier (team request):** "A different dose of the same ingredients counts as a different composition, so strength variants of a high-alert drug (e.g. midazolam 1 mg vs 5/10 mg) are Critical; of the 334,944 Critical brand-name pairs, 17,304 (5.2%) are such same-ingredient, different-dose pairs (1,442 of 9,454 at the strict cut-off)." Source: `results/rq4_critical_split.csv`.
- **High-alert mapping** (`src/dawasafe/risk/high_alert.py`): ingredient names and ISMP class examples, action/chemical-class patterns for class items, and ANTI NEOPLASTICS for chemotherapy. Route restrictions apply.
  - Class items without ISMP examples are matched by an ingredient list where one is needed: opioids (section 6a).
- **Audit outputs:**
  - counts at the declared threshold and at a strict cut-off of 0.9 (headline);
  - a threshold curve;
  - breakdowns by relation, therapeutic class and confusion type (brand extension; different stems from the same company; different companies; strength variant);
  - an illustrative top 25;
  - generic-named products in a separate section;
  - a same-name table: identical brand names used by different companies for drugs that share no ingredient.
  - Source: `results/audit_report.md`.

### 6a. Bug fix after the first audit (2026-10-23; `results/data_issues.md` rows 49–50)

Two matching bugs were fixed and the audit re-run. The danger weights, tiers, model, features and confusability scores did not change. The scores were verified identical, and the Phase 6 form pairs were not regenerated.
- **Opioid combinations were not flagged high-alert.** The ISMP item "opioids, all routes" has no examples, so it was matched only through the 250k action class, which combination products lack. It is now also matched by ingredient. The ingredient list contains every A-Z ingredient whose single-ingredient products carry an opioid action class: buprenorphine, butorphanol, codeine, dextropropoxyphene, ethylmorphine, fentanyl, morphine, nalbuphine, pentazocine, pethidine, tapentadol, tramadol.
- **"Paracetamol/acetaminophen"** (an A-Z spelling) is now merged into paracetamol, so these compositions compare equal to paracetamol ones.
- **Other slash spellings of one drug** (`results/data_issues.md` row 52): methylcobalamin/mecobalamin, ursodeoxycholic acid/ursodiol, human insulin/soluble insulin (regular insulin) and insulin isophane/nph (NPH) were merged into their standard names. Insulin spellings were merged only within one insulin type. 55 products changed (distinct ingredient names 1,718 → 1,714). No pair label, high-alert flag or audit count changed (verified), so the table below is unchanged by this step.

| Quantity | Before | After |
|---|---|---|
| High-alert products (of 253,973) | 11,392 | 12,702 |
| Brand units with an opioid ingredient left unflagged (of 1,580) | 1,159 | 0 |
| Candidate pairs with a high-alert side | 685,796 | 797,812 |
| Critical pairs, brand names, declared threshold | 284,512 | 334,944 |
| High / Moderate pairs, declared threshold | 2,683,432 / 1,171,564 | 2,642,435 / 1,161,505 |
| Critical pairs, strict cut-off 0.9 | 7,760 | 9,454 |
| Critical split: different ingredients / same ingredients, different dose | 268,797 / 15,715 | 317,640 / 17,304 |
| Critical-pair sides with an opioid | 20,660 | 78,778 |
| Confusable brand-name pairs with different compositions, 0.9 | 138,395 | 138,373 |
| Strict brand-extension stems with different drugs | 27,581 | 27,579 |
| Same-name brands (different companies, no shared ingredient) | 2,187 | 2,186 |
| Alert index: Critical partner rows | 21,424 | 25,477 |
| Partner alerts per page, team policy (perfect text) | 1.124 | 1.230 |
| Pages without a known LASA brand that get an alert (team policy) | 36.2% | 40.8% |

Sources: `results/rq1_tier_counts.csv`, `results/rq4_critical_split.csv`, `results/rq4_critical_high_alert_items.csv`, `results/rq1_cutoff_sensitivity.csv`, `results/phase5_rx_metrics.md`. Re-run commands: `phase2_clean.py`, `phase2_extension_audit.py`, `phase3_features.py`, `phase4_audit.py --relabel`, `phase5_build_alert_index.py`, `phase5_rx_eval.py`, `phase7_alert_burden.py`, `phase7_export_app_data.py`, `phase8_paper.py`.

## 7. Prescription pipeline (Phase 5)

- **Synthetic generator** (`src/dawasafe/rx/synth.py`, `degrade.py`; seed 42):
  - 1000 pages: 6 templates (clinic letterhead, hospital OPD, e-prescription, pharmacy bill, table, numbered list) and 4 font families (sans, serif, mono, narrow), 250 pages each.
  - 3–6 real A-Z brands per page with real strengths and dosing patterns. People and clinics are fictional.
  - Difficulty: clean 334 (flat scan); medium 333 (tilt 1–3°, mild blur, uneven light, noise, JPEG 70–85); hard 333 (tilt 3–7°, strong blur, shadow, fold, 40–60% downscale, phone noise, JPEG 35–60).
  - Content: 500 pages with a brand from the Indian ground truth (380 LASA, 120 disambiguation cases with a strength or form clue) and 500 without.
- **OCR** (100-image benchmark: 34 clean / 33 medium / 33 hard, CPU, one engine at a time): PaddleOCR 3.7 (PP-OCRv5 mobile, separate Python 3.12 environment), Tesseract 5.4 (PSM 3), EasyOCR 1.7.2. Source: `results/phase5_ocr_comparison.md`.
- **Matching** (`src/dawasafe/rx/match.py`):
  - A medicine line is detected by its dosage-form word or strength, and dosing and price columns are cut.
  - The brand is parsed into stem, variant and strength, then matched to the catalogue (exact, then rapidfuzz ratio ≥ 85 with the same first letter). A brand written together with its suffix is split ("PanD").
  - The printed suffix is resolved to a catalogue unit ignoring release codes; an unknown variant is reported as not found, with no composition shown.
  - Brand-match accuracy is pooled over medicines. Both Phase 5 tables use this same matching (revision 2026-10-21).
- **Alert policy** (team decision, `config/rx_alerts.json`; not tuned on the synthetic pages):
  - **known confusion:** verified Indian ground-truth pairs plus 30 ISMP pairs whose names are both A-Z brands with different compositions; always shown.
  - **possible confusion:** model partners with score ≥ 0.9, Critical tier only, at most 2 per medicine.
  - **same-name warning.**
  - The app adds **brand-extension** alerts as soft "Check the suffix" notes, which are full warnings only if the extension adds a high-alert drug or changes the therapeutic class. When the two units' main manufacturers differ (same stem, different company), an escalated alert is labelled "Similar name, different company" instead of "Brand extension"; the escalation rule is the same (5,661 of 13,738 escalated pairs; `results/phase8/extension_escalation_counts.csv`). These are **not** part of the Phase 5 metrics.
  - **App improvements (2026-10-25, after testing the app on a new bilingual hospital printout; not part of any reported metric).** The Phase 5 and Phase 6 results (synthetic; real v1 main, v2 optimistic) are unchanged.
    - A medicine that is not a catalogue product (a near spelling, or a suffix the brand does not have) shows "Not found in our data (2022)". The similar catalogue product appears only as a look-alike warning, never with its composition, class, use or alerts as if it were the prescribed medicine.
    - Ingredient lines printed under a brand (also when they wrap over several lines) are attached to that medicine instead of being matched as brands. Ingredients are recognised against the catalogue's ingredient names. A line directly under a recognised brand may also match that brand's own ingredients despite OCR errors (rapidfuzz ratio of at least 80, also after mapping confusable letters such as i/o and z/t: "CONNARITINE" for cinnarizine). It is never matched against other brands' ingredients. With OCR boxes, a composition line belongs to the nearest medicine line above it in the same column (OCR engines return tables row by row, with the dose and duration cells in between). The "differs" note is shown only when a printed ingredient is missing from our data, not when OCR read only part of the composition.
    - When a printed composition clearly differs from the catalogue's, a neutral note says so and says the product may have changed.
    - List markers other than numbers ("i)", "(ii)", "iv.", "a)") are removed before matching. A brand name of one or two letters (263 in the catalogue) matches only when the line is just that brand (its letters, ignoring numbers): "i) TAB, PRAZINDIA 2,5MG" no longer matches the brand "I".
    - These rules are on only in the app (`BrandMatcher(app_rules=True)`, `compositions=True`). A synthetic re-run with all of them switched on (`--app-rules`) gave output identical to version 2, except one fewer wrong Tesseract match on one page (`results/phase5_v2_compositions/README.md`).
- **Context disambiguation** (fixed heuristic log-odds, not learned):
  - prior +1.0 for the printed name;
  - ±2.0 if the printed strength exists for only one brand;
  - ±1.0 for the dosage form;
  - ±0.5 per co-prescribed medicine sharing a class with only one side.
  - A tie is shown as "Uncertain". Each case is scored as written and swapped.
- **Metrics** (by difficulty and text source; synthetic only):
  - brand match (stem; stem + variant);
  - known-pair alert recall (model only; with the list, which is lookup);
  - known-pair precision;
  - alerts per page and the share of no-known-LASA pages alerted (an upper bound on false alarms);
  - disambiguation correct / uncertain / wrong.
  - Source: `results/phase5_rx_metrics.md`.
- **App alert burden** (clean pages, `scripts/phase7_alert_burden.py`): share of pages with at least one warning, with extension alerts counted vs as notes.

## 8. Validation (Phase 6)

- **Pharmacist rating study:** 200 pairs, stratified by model score (high/medium/low), shuffled, scores hidden (`results/phase6/pharmacist_form_pairs.csv`, Google Form in 4 sections of 50). The plan allowed several raters (Fleiss' kappa, majority vote); the study was finalised with **one rater** (team decision 2026-10-26: no second rater).
  - **[PLACEHOLDER: the pharmacist's experience, dates, consent procedure]** One licensed pharmacist rated all 200 pairs. The ratings were typed in a document as Yes/No, with a 1–5 likelihood score for Yes, and transcribed as written to `results/phase6/pharmacist_ratings_rater1.xlsx`. There were no "Unsure" answers.
  - Analysis (`scripts/phase6_ratings.py`, output `results/phase6/pharmacist_rating_report.md`): **single-rater**. The reference is this one pharmacist's Yes/No, not a majority vote, and inter-rater agreement (Fleiss' kappa) cannot be computed. The script's multi-rater code (kappa, majority vote) is kept but unused.
    - Model scores come from the hidden key (audit model and runner-up); nothing was re-trained.
    - Metrics: ROC-AUC and PR-AUC; precision, recall and F1 at the pre-set thresholds 0.342 (audit) and 0.9 (app); Spearman correlation with the rating; share rated confusable per stratum.
    - Error analysis: false positives and negatives, with name-similarity descriptors; the reasons are for the team to fill in.
    - CIs: bootstrap over pairs (2,000, seed 42). No threshold was tuned on these ratings, and `config/rx_alerts.json` is unchanged.
    - Because the pairs were sampled by score stratum, precision and recall describe the form's sample, not the market.
    - **Post-hoc sensitivity analysis** (decided after the ratings were seen; reported next to the main Yes/No result, never instead of it): only Yes answers with a score of 4–5 count as confusable, and Yes answers with 2–3 count as not confusable (`results/phase6/pharmacist_rating_sensitivity.csv`). Same thresholds and metrics.
      - Rater's criterion (confirmed by the rater after the ratings): she marked "Yes" whenever confusion between the two names was plausible, even if unlikely (a conservative criterion). She described scores of 4–5 as likely to cause confusion in practice, 3 as sometimes, and 2 as unlikely. This supports the post-hoc sensitivity analysis (only scores 4–5 count as confusable), which remains post hoc and is reported next to the main Yes/No result.
    - Error analysis: an automatic flag marks names that rhyme but start with different letters (no shared first letter; a shared ending of 3 or more letters). No features were added for this.
  - **App alert cutoff:** the possible-confusion cutoff stays at 0.9 (`config/rx_alerts.json`, unchanged).
    - Reason: against the single pharmacist, scores of 0.9 or more had precision 0.982 [0.941, 1.000], so almost every alert shown was a pair she judged confusable. Recall was 0.379, so the app shows fewer alerts but rarely a false one, which keeps the alert burden low for users.
    - This is the final cutoff for this project. It rests on one rater, and the threshold was set before the study (not tuned on the ratings).
- **Real prescriptions:** 20–40 anonymised printed prescriptions, labels typed by the team. Run through the same pipeline and reported separately from synthetic results, never pooled.
  - Forty printed prescriptions were collected from multiple hospitals in Pune with the consent of the patients or the dispensing pharmacy. Each image was cropped to the medicine section, and any remaining identifying details (names, signatures, stamps, dates, registration numbers) were blacked out manually. Image metadata was removed. One duplicate was removed, leaving 39 prescriptions with 207 medicine lines.
  - OCR engines: PaddleOCR (PP-OCRv5 mobile, CPU) and Tesseract, each evaluated separately.
  - Preparation (`scripts/real_rx_prepare.py`, 2026-10-24): 42 images received. Metadata was stripped losslessly and stripped again after the team's manual redaction. One duplicate (an uncropped copy of another image) and one non-prescription image were deleted. One handwritten prescription was excluded from the printed set. 39 printed images remain (`rx_001`–`rx_039`).
  - Labels (`scripts/real_rx_labels_xlsx.py`): 229 lines were AI-drafted by eye from the images, without OCR, the app or the brand database.
    - The 32 low-confidence rows were verified by one team member.
    - The other 197 were not checked individually. A random spot-check of 30 of them (seed 42, `scripts/real_rx_spotcheck.py`) found **30 of 30 correct** (brand and strength as printed; one team member). With 30/30 the 95% upper bound on the error rate of the unchecked rows is about 10% (rule of three), so a few label errors may remain.
  - Each label line gets a `line_category`, which decides the metrics it counts in:
    - `medicine`: all metrics.
    - `handwritten_line` (written by hand on a printed prescription): excluded from the printed OCR metrics.
    - `non_medicine` (sweetener, nutritional product): excluded from brand-match accuracy and still counted for false alarms.
    - `unreadable` (marked by the team): excluded from accuracy.
    - `struck_through` (the whole line crossed out by the doctor): excluded from accuracy.
  - Syrup dose volumes (e.g. "3 ML" per dose) are not product strengths. They are kept in the notes and the strength is left blank.
  - Evaluation (`scripts/real_rx_eval.py`, output `results/phase6/real_rx_metrics.md`): the Phase 5 checker and alert policy, unchanged and not tuned on these prescriptions.
    - Label brands are mapped to the catalogue by exact lookup only, so a label is never "corrected" by the system under test. 151 of the 207 medicine lines (72.9%) name a brand that is in the about-2022 catalogue.
    - Metrics: brand-name character accuracy; brand match (stem, and stem + variant) over in-catalogue lines; false matches per page; alerts per page and the share on false matches; known-pair alert recall and precision; seconds per image.
    - Misses are sorted into three groups: brand not read, medicine line not recognised by the line rules, and read but not matched.
    - Disambiguation and the strip check are not evaluated: there is no ground truth for the intended drug, and no strips.
  - **Version 1 and version 2 medicine-line rules.**
    - **Version 1** (the pre-declared rules) is the main real-prescription result: `results/phase6/real_rx_metrics.md`, frozen at commit 74800de.
    - **Version 2** adds general rules found in the error analysis (`dawasafe.rx.match` docstring):
      - form word after the name;
      - form word joined by "." or ",";
      - list number glued to the line;
      - "T"/"C" for tablet/capsule;
      - letters misread as digits in strengths (O→0, B→8, S→5, I/l→1);
      - bare-number strengths of at most 4 digits;
      - bracketed composition cut;
      - more header words skipped.
    - Nothing in version 2 was written for a specific prescription. Each pattern has a unit test.
    - On the synthetic pages version 2 is no worse, except EasyOCR on hard pages: +0.03 false matches per page, 1 more in 100 pages (`results/phase5_v2/README.md`).
    - Version 2 on the same 39 prescriptions is reported only next to version 1, labelled **"after error analysis (optimistic)"** (`results/phase6/real_rx_v2_optimistic_metrics.md`). The rules were designed on these prescriptions, so it overestimates performance on new ones. (A fresh printed test set was collected later; see "Fresh printed test set" below.)
  - **Handwritten prescriptions (planned, team decision 2026-10-24):** 10–15 handwritten prescriptions in `data/prescriptions/real/handwritten/` (numbered from `rx_040`).
    - Preparation: metadata strip, privacy check and label drafts by vision only (`type = handwritten`, every row verified by a person).
    - After verification: (a) the OCR pipeline, as an exploratory handwriting result; (b) a typed-input test using the verified labels.
    - Both are reported separately from the printed results.
  - **Fresh printed test set (evaluation plan, written 2026-10-26 before anything was run on it).**
    - Data: 16 printed prescriptions and pharmacy/hospital bills (`data/prescriptions/real_v2/printed/new_001`–`new_016`), cropped and anonymised by the team. None was run through the app or used for any fix.
    - Preparation (`scripts/real_rx_prepare.py --set real_v2`): metadata stripped and checked; perceptual-hash duplicate check against each other and against all earlier images; privacy check by eye.
    - Labels (`scripts/real_rx_labels_xlsx.py --set real_v2`, `data/prescriptions/real_v2/labels.xlsx`): drafted by eye from the images only, without OCR, the app or the brand database. Same columns, `line_category` values and rules as the 39. Every low-confidence row is verified by the team before any run. One new kind of line: medical devices and supplies on bills (syringes, needles, catheters, lancets) are `non_medicine` (excluded from brand-match accuracy, still counted for false alarms).
    - System: the **frozen app version, commit `12b42d5`**, with the app rules on as used in the app (`BrandMatcher(app_rules=True)`, `compositions=True`) and the alert policy in `config/rx_alerts.json`. Before the run, `git diff 12b42d5 -- src/dawasafe/rx config/rx_alerts.json` must be empty; the commit hash used is written into the result file.
    - OCR engines: **PaddleOCR (main result)** and Tesseract, each evaluated separately.
    - Metrics: the same as the real version 1 evaluation: brand-name character accuracy; brand match (stem, and stem + variant) over medicine lines whose brand is in the about-2022 catalogue (exact lookup of the label, never corrected by the system); wrong matches per page; alerts per page and the share on wrong matches; known-pair alert recall and precision. Misses are sorted into the same three groups.
    - Confidence intervals: 95% percentile bootstrap, 2,000 resamples, seed 42, resampling prescriptions, not lines (`cluster_bootstrap_ci`). With 16 prescriptions the intervals will be wide.
    - **Same-patient clusters (team decision 2026-10-26, before the run):** new_009, new_011 and new_012 (a prescription and two pharmacy bills with the same medicines) are resampled together as one cluster, and new_008 and new_010 as another. The 16 images are therefore 13 bootstrap clusters.
    - **Breakdown by document type:** 11 prescriptions and 5 pharmacy/hospital bills (new_004, new_011, new_012, new_013, new_016). Every metric is reported for all 16 and separately for prescriptions and bills.
    - Labels as verified (2026-10-26): all 83 rows checked by one team member, no brand corrections. `line_category`: 69 medicine, 14 non_medicine. Medical devices and supplies (syringes, needles, catheter, lancets, including PERFEKTUM, which the team identified as a syringe brand) and generic IV fluids (NS, DNS) are `non_medicine` (team decision). The 39 have no NS/DNS lines, so they are unaffected.
    - **Run once on 2026-10-26** at commit `1543333` (safeguard passed: `src/dawasafe` and `config/` identical to `12b42d5`; the processed data tables date from 2026-10-23, before the freeze). Results: `results/phase6/real_rx_fresh_metrics.md`.
    - Alerts are counted as in the version 1 evaluation (the Phase 5 policy, brand-extension "Check the suffix" notes not included). One extra row also counts the extension notes, as the app shows them. Brand matching is the app's (`app_rules=True`, `compositions=True`) in both cases.
    - **Run once.** The results are reported whatever they are. No fixes and no re-runs on this set; the output file is written once and the script refuses to overwrite it.
    - Reporting: an **independent check of the final app**, shown next to version 1 on the 39 (brand match 0.72, the pre-declared result) and version 2 on the 39 (0.93, "after error analysis (optimistic)"). It is never pooled with the 39 or with the synthetic results.
  - Confidence intervals: 95% percentile bootstrap, 2,000 resamples, seed 42, resampling **prescriptions, not lines** (`dawasafe.models.metrics.cluster_bootstrap_ci`). Lines on one prescription are not independent.
  - Some prescriptions look like repeat visits of the same patient (similar medicine lists on different visits). Prescriptions are therefore not fully independent either. This is reported as a limitation; patient identity is not recorded, so the grouping cannot be checked.

## 9. Reproducibility

- Python 3.14 project environment (`.venv`); PaddleOCR in a separate Python 3.12 environment (`.venv-paddle`). CPU only, on a 6 GB RAM laptop.
- Fixed seed 42 everywhere (training data, folds, models, bootstrap, generator).
- Each phase runs from `scripts/` (see the README). The tests (`pytest`) cover the parser, normaliser, features, matching, alerts and the app.
- **Frozen app version for the final evaluation (team decision 2026-10-25): commit `12b42d5936cffe8486693b8245618763cf33593a`** (`12b42d5`). The prescription checker, its matching rules (including the app rules of 2026-10-25) and `config/rx_alerts.json` are fixed at this commit. No more fixes based on the 39 real printed prescriptions. A fresh test set of 10–15 new printed prescriptions, not seen during development, will be evaluated with this version and reported separately.
- **App changes after the freeze (post-evaluation, 2026-10-26, commit `77bcd95`).** Made after the fresh-set evaluation was run once with `12b42d5`. They change no reported number: the fresh-set, real v1/v2 and synthetic results stay as reported.
  - **Bill quantities** (`dawasafe.rx.match.strip_quantity`, `join_quantity_cells`; app rules only): a leading bill quantity ("15xTAB", "10 x CAP", "1x30 CA", "2 STRIP", also OCR digit look-alikes such as "1OxCAP", "1.5xTAB") is removed, and a row that starts with one is an item line. A quantity read as its own OCR cell is joined to the product cell in the same row. Strength numbers are not taken as quantities: "x" must be followed by a space, digit, pack or form word, and a number followed by a unit stays a strength ("2 x 500 mg"). Unit tests include these negatives. Synthetic check with all app rules: identical to the previous app-rules run (version 2 except one fewer Tesseract wrong match on rx_0225); the synthetic pages have no quantity column.
  - **"Check the suffix" notes collapsed:** one line per medicine ("N related products with other suffixes", show/hide) that expands to the same safety text and list. Warnings (known confusion, possible confusion, escalated brand extension, similar name different company, same name, look-alike of a medicine not in our data) stay fully visible.
  - Visible items per page on the fresh 16, app view only (`scripts/app_visible_items.py`, `results/app_visible_items_fresh.csv`). PaddleOCR: frozen app 5.44 (2.19 warnings + 3.25 open note items) → current 4.38 (2.44 warnings + 1.94 collapsed lines). With the frozen matcher, the display change alone gives 4.13. Tesseract: 3.44 → 2.62. The quantity rule adds 0.38 medicines per page on two bills (new_011, new_012), and +0.25 warnings per page. These are "not found in our data" look-alike warnings caused by OCR errors in the newly read lines (e.g. "MEBTCARD H" fuzzy-matched to Metcard, "STAMLO S MG" with S for 5). No metric is computed from this.
- **Post-freeze UI change (wording/layout only, 2026-10-26):** the footer on every page keeps only the disclaimer block and the bottom line; the team details and the full data credits (Kaggle datasets with authors, the published look-alike pair sources, the ISMP note) moved to their own sections on the About & method page. No matching, alert or metric change. Screenshots in `results/app_screenshots/` were retaken (light and dark).
- **Post-freeze description-only change (2026-10-26):** the `_doc` text in `config/rx_alerts.json` now says the 0.9 cutoff was set before the pharmacist study and kept after the single-rater validation (precision 0.98). No value changed. Because of this edit, `config/` is no longer byte-identical to `12b42d5`, but every setting is.
- Frozen artefacts: Phase 4 audit model (`models/phase4_audit_lgbm.joblib`, local only), `config/danger.json`, `config/rx_alerts.json`.
