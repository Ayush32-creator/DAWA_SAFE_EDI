# Data issues log

Issues found in the source data. Raw files are never modified; each entry says how the issue is handled downstream.

## Kaggle tables (Phase 1 profiling)

| # | File | Issue | Handling |
|---|---|---|---|
| 1 | A-Z (`A_Z_medicines_dataset_of_India.csv`) | 5 fully duplicated rows (apart from `id`); 4,365 product names occur more than once; 490 product names map to more than one composition string. | Kept. Phase 2 de-duplicates; the multi-composition names feed the same-name warning (Phase 4). |
| 2 | A-Z | `type` is `allopathy` for every row, so it carries no information. | Ignored. |
| 3 | A-Z | Some prices are 0 (minimum ₹0). | Prices are not used for name similarity; flag if used later. |
| 4 | 250k (`medicine_dataset.csv`) | `id` does **not** match A-Z `id` (names agree on only 0.03% of id-matched rows), even though 88.8% of A-Z names appear in 250k. | Join on the normalised product name, not on `id`. |
| 5 | 250k | 24,204 fully duplicated rows (apart from `id`). | De-duplicate on join. |
| 6 | 250k | `Chemical Class` and `Action Class` are missing for about 44% of rows; `Therapeutic Class` is missing for 69 rows. | Danger scoring falls back to `Therapeutic Class`, then the IMD `sub_category`. |
| 7 | IMD (`indian_medicine_data_mohneesh7.csv`) | 187,969 of 195,605 rows are exact duplicates on the five short columns, leaving only about 7.6k distinct products (7,465 distinct names). It is a small supplement, not a full catalogue. | Use only as a source of `sub_category` and descriptions; de-duplicate on load. |
| 8 | IMD | `product_price` is a string with a ₹ sign and is missing for 9.9% of rows. | Parse only if needed. |

## ISMP Confused Drug Names PDF (June 2024 edition)

| # | Issue | Handling |
|---|---|---|
| 9 | Page 9 prints "PHYSostigmine → pyRIDostigmine**e**" (extra "e"); page 10 has the reverse pair spelled correctly. | Corrected via `KNOWN_TYPOS` in `src/dawasafe/data/ismp_confused.py`; the `raw_*` column keeps the printed text. |
| 10 | 11 pairs share the same name once bracketed notes are removed (e.g. Dramamine (dimenhydrinate) vs Dramamine (meclizine), Afrin, Fastin, Viramune, Zavesca). These are same-brand-different-product cases, not spelling look-alikes. | Kept and flagged `same_name_after_clean = True`. Phase 4 must decide whether to exclude them from similarity training (they would be trivial positives). |
| 11 | Some entries are drug classes or generic descriptions, not single names (e.g. "proton pump inhibitors", "HMG-CoA reductase inhibitors", long combination generics). | Kept; flag for review when building training positives in Phase 4. |

## Kaggle composition format

| # | Issue | Handling |
|---|---|---|
| 12 | A-Z has only two composition columns (`short_composition1/2`), so products with 3+ ingredients are truncated (e.g. Zerodol-SP is listed as aceclofenac + paracetamol, without serratiopeptidase). | Composition agreement treats a subset as `partial`. Phase 2 should take full compositions from mohneesh7 `salt_composition` where names overlap, and report the limitation. |

## Ground-truth workbook vs Kaggle (Phase 1 matching)

Found by `scripts/phase1_match_ground_truth.py`. The published values are unchanged; see `composition_conflict_a/b` and `kaggle_composition_a/b` in `data/ground_truth/ground_truth_matched.csv`.

| # | Pair | Issue |
|---|---|---|
| 13 | 18 brand mentions (14 in the Indian test set) | The brand name is found in A-Z but the A-Z product contains a different drug from the published generic (`composition_conflict = True`). Causes: the brand name is reused by another company (e.g. Dan = nandrolone in A-Z vs diclofenac published; Loram = lorazepam vs losartan+ramipril; Gamet = clomiphene vs gabapentin+mecobalamin; Fegem = febuxostat vs iron+folic acid; Acifix = rabeprazole vs antacid), known source errors (Perinorm, Misoprost), or the intended same-name cases (Medzol, Flucor, Linamac, Oceph). A person must decide per pair whether the published or the Kaggle composition applies. |
| 14 | M29 Clomine/Clozine | The sheet notes "both are clomipramine", but A-Z lists Clozine as **chlorpromazine**. If A-Z is right, the pair is a different-drug pair (`different_drug` would change from No to Yes). Needs review. |
| 15 | H60 Brozedez SF | Source typo for Bro-Zedex SF (closest A-Z match score 90). Left as `needs_review` because the generic is "(verify)". |
| 16 | 81 brand mentions | `needs_review`: no exact name match and no confident fuzzy match. Most are old brands (2010/2016 sources) that are probably discontinued; the closest fuzzy candidates are often the brand's own LASA partner or an unrelated brand, so they were deliberately **not** accepted automatically. |

## Phase 1 review fixes (2026-10-16)

| # | Issue | Handling |
|---|---|---|
| 17 | M20 Ocef was reported as a composition conflict (cephalexin published vs cefuroxime), but one of Ocef's A-Z compositions is **cefalexin**: the "conflict" was British vs American spelling (cephalexin/cefalexin scored 84, below the 90 ingredient threshold). | Ingredient comparison now normalises spelling first (ph→f, y→i, oe/ae→e) on both sides. Conflicts went from 19 to 18 overall and from 15 to **14** in the test set. |
| 18 | M29 Clozine: published clomipramine vs A-Z chlorpromazine. | Team decision: published value kept; `generic_corrected_b = chlorpromazine` with status `pending_review`; flagged in the review sheet. |
| 19 | Brand-name reuse | 14 test-set brands, listed in `results/brand_name_reuse.csv`. The A-Z composition is used for danger scoring (`generic_current_*`); none is confirmed until the review. Perinorm and Misoprost are labelled as source errors because the workbook notes say so for that brand. |

## Phase 2 cleaning

| # | Issue | Handling |
|---|---|---|
| 20 | Every near-duplicate ingredient pair in A-Z (fuzzy ratio ≥ 92, neither name contained in the other) is two **different** drugs: arteether/artemether, vitamin b12/b2, interferon alpha 2a/2b, potassium citrate/nitrate, calcium acetate/lactate, triamcinolone acetonide/hexacetonide, … | No automatic fuzzy merging of ingredients inside the catalogue. Only a curated INN spelling map (`INGREDIENT_SYNONYMS` in `normalize.py`) and `sulph→sulf`. Fuzzy matching is used only for cross-source lookups (ground truth, ISMP) with composition checks. |
| 21 | A-Z spells some ingredients in old/BAN forms or with typos (amoxycillin, tazobactum, adrenaline, phenobarbitone, thyroxine, flupenthixol, sulph-). | Mapped to INN names. |
| 22 | Product-name parsing limitation: numeric brand suffixes are read as strength ("Doxy-1" → stem doxy, strength 1; "Liv 52" → stem liv, strength 52). | Accepted; affects few brands. Listed as a known limitation in `brand_parser.py`. |
| 23 | A short first word is shared by unrelated brand families (e.g. stem `met`: 74 products, 19 ingredient sets, several manufacturers). | Kept as one stem (the name a pharmacist sees is the same); `n_compositions` and `n_manufacturers` per stem show the mix. |
| 24 | 418 product names map to more than one ingredient set. | Flagged `name_multi_composition`; input for the same-name table (Phase 4). |

## Ground-truth review scope (team decision, 2026-10-16)

| # | Decision | Effect |
|---|---|---|
| 25 | The full manual review (4 review sheets) is **not** done. | All **161** Indian test pairs are used for the RQ2/RQ3 name tests (`use_name_test`), including brands not found in Kaggle. Only pairs with **both brands confidently matched** (status exact, fuzzy, generic_name, or confirmed `reviewed_match`) are used for danger scoring and blocking recall (`use_kaggle_tasks`; currently 102 pairs, of which 98 have A-Z stems for blocking recall). Brands still `needs_review` count as not found for these two tasks. |
| 26 | Instead, a quick confirmation sheet (`data/ground_truth/review/quick_confirm.xlsx`, 71 brands + 1 correction row) gives one pre-filled best guess per needs_review brand with a one-line reason (22 product guesses, 49 "not found"). | When the team ticks Yes/No, `scripts/phase1_merge_review.py` uses Yes rows, treats No rows as not found, rebuilds the test sets and recomputes blocking recall from the saved candidates. Until then, the numbers above are based on the automated matches only. 7 guesses are marked CAUTION (similar name and same drug, but a different first letter, so possibly another brand). |

## Phase 3 features and labels

| # | Issue | Handling |
|---|---|---|
| 27 | ISMP high-alert items that cannot be read from brand data: oral sedation *in children*, epidural/intrathecal route, dextrose/sodium chloride concentration thresholds, sterile water volumes, dialysis, cardioplegic and parenteral-nutrition solutions. | Not mapped (listed in `src/dawasafe/risk/high_alert.py`); route-limited items (IV/IM/SC) only flag injectable products. Lidocaine injections whose action class is "local anaesthetic" are not flagged as antiarrhythmics. 11,392 products are flagged high-alert. |
| 28 | A stem can contain several drugs, so cross-stem composition labels use each stem's **primary** composition (most common salt-free ingredient set among live products). | Labels are approximate for mixed stems such as `met`; `n_compositions` in `stem_profiles.parquet` shows which stems are mixed. Extension pairs use stem+variant profiles. |
| 29 | 15% of candidate pairs (1.43M) have no therapeutic class on at least one side. | Labelled `diff_ingredients_class_unknown`; Phase 4 must decide how danger scoring treats them. |
| 30 | `soundex_eq`, `metaphone_eq` and `nysiis_eq` are 0 for most known LASA pairs (median 0): exact phonetic-code matches are rare even for confused names. | Kept; the graded `metaphone_sim`/`nysiis_sim` features carry most of the sound-alike signal. |

## Quick confirmation merged (team decisions, 2026-10-17)

`data/ground_truth/review/quick_confirm.xlsx` was completed (72 rows: 24 Yes, 48 No) and merged with `scripts/phase1_merge_review.py --rematch`. The audit of every note that was read is in `data/ground_truth/review/note_matches.csv`.

| # | Issue | Handling |
|---|---|---|
| 31 | For many No rows, the team's note names the real product, found on Indian pharmacy sites (e.g. "Exists: Acein 10mg (enalapril), PharmEasy"). | Team decision: notes are parsed (`review.parse_note_product`; 4 notes that the patterns cannot read are listed in `NOTE_OVERRIDES`). The product is then looked up in A-Z (exact name, then same stem **and** variant) and mohneesh7. 36 No rows were resolved this way: **6 found in Kaggle** (Farizyme, Dax LA, Sesil, Diovol, L Cot Kit, Tigyced) and **30 found only outside Kaggle** (status `outside_kaggle`, with the composition from the note). The remaining 12 No rows say "different brand, only the drug matches" and stay not found. H12-a Tigeced and H02-a Alnacob OD were match rows ticked No, but their notes name the real product, so they were treated the same way. |
| 32 | Brands outside Kaggle have a known composition but no A-Z stem. | New flag `use_danger_scoring` (both compositions known: **134** pairs). `use_kaggle_tasks` (both brands in Kaggle, used for blocking recall) covers **112** pairs, up from 102. |
| 33 | Published generics that name a category (Enzymes, Multivitamin, Antacid, Vitamins, protein/vitamin supplement) were never counted as matching a specific ingredient. | Team decision: a category now matches the ingredients it covers (`ground_truth.CATEGORY_MEMBERS`), e.g. Enzymes = pancreatin. In automatic matching, Farizym moves from needs_review to fuzzy. "Ayurvedic medicine" cannot be checked against herbs, so it never counts as a conflict (`UNCHECKABLE_CATEGORIES`). |
| 34 | Brand-name reuse. | Team decision: Dan, Loram, Oceph (M35, both sides), Oceoh→Oceph (M20), Acnesol, Acensol→Acnesol (M34) and Acnesol-T are **team-confirmed reuse** (`TEAM_BRAND_REUSE`), and Clozine is a **team-confirmed source error** (`TEAM_SOURCE_ERRORS`). `results/brand_name_reuse.csv` now lists 19 brands: 8 team-confirmed reuse, 1 team-confirmed source error, 2 source errors noted in the workbook, and 8 still unconfirmed (Gemcal, Alergin, Piplar, Bioclox, Acifix, Fegem, Gamet, Intax). Team-classed conflicts no longer count as needing review. |
| 35 | The Clozine correction row was ticked Yes, but corrections were never applied: `apply_review` skipped decision rows without a match decision. | Fixed. Clozine now uses chlorpromazine (`generic_corrected_status_b = confirmed`); 0 corrections pending. |
| 36 | Notes that look like typos of another brand (Oceoh→Oceph, Acensol→Acnesol, Amentral→Amantrel, Tecoced→Tecocide/Tecocef) are not confirmed by the team. | Kept as not found; Oceph and Acnesol are listed as reuse evidence only. |
| 37 | Vorth-P: the note names "Vorth P 40mg Injection" (parecoxib). A-Z has stem `vorth` only as Vorth TP (tapentadol). | Stem hits must match the variant (and the note's drug), so Vorth-P is `outside_kaggle` (parecoxib). Alnacob OD exists according to the note, but no composition is given and the published generic is "(verify)", so its composition stays unknown. |

After the merge: 161 test pairs (unchanged); 10 pairs still need review (the 8 unconfirmed reuse brands plus the 2 workbook-noted source errors). Blocking recall: **90/107 = 84.1%** (before the merge: 84/98 = 85.7%). The 9 newly evaluable pairs include 6 recalled and 3 missed (Farizym/Fasigyn, Daonil/Diovol, Gemcal/Cipcal); the candidate set itself is unchanged.

## Team decisions after the merge review (2026-10-18)

| # | Issue | Handling |
|---|---|---|
| 38 | **Limitation:** 8 brands are possible brand-name reuse that nobody has confirmed (Gemcal, Alergin, Piplar, Bioclox, Acifix, Fegem, Gamet, Intax), and the source errors noted in the workbook (Perinorm, Misoprost) are not confirmed either. | Team decision: no further review. They stay "unconfirmed" in `brand_name_reuse.csv`; their current A-Z composition is used for danger scoring, and the paper lists them as a limitation. |
| 39 | **Limitation:** blocking recall is 84.1% (90/107), below the 90% target. | Accepted by the team; reported as an audit limitation. RQ2 test pairs are scored directly, independent of blocking (Phase 4), so this affects only the market audit's coverage (RQ1). |
| 40 | Brand-extension count (Phase 2 EDA: 29,998 stems, now 30,292 after the parser fixes) used a loose rule. | 30-sample audit (`results/phase2_extension_audit.md`): parse correct 30/30; 29/30 confirmed extensions with a different drug (Acuflu: the drug difference lies inside one variant). Stricter counts: 30,077 at variant level, **27,581 within one manufacturer**. Report the stricter figure for CDSCO. |
| 41 | A-Z lists "Olkem H 40mg Tablet" (Alkem) as pantoprazole; the other Olkem-H products are olmesartan + hydrochlorothiazide. Probably an A-Z data error. | Kept as published in A-Z; noted here. |

## Phase 4 (model, danger, audit)

| # | Issue | Handling |
|---|---|---|
| 42 | 10 ISMP positives reduce to the same stem+variant on both sides, so their name features are identical strings: they differ only in strength, number or descriptor words (e.g. "Viokase" vs "Viokase 8"; "Claritin" vs "Claritin Eye"). | Dropped from training positives, as for the 11 same-name pairs. This is strength/form confusion, which the name model cannot represent. |
| 43 | Shortcut risk: the features carry name-style signal. The style probe tells ISMP-name negatives from Indian negatives with AUC 0.72 on random negatives and 0.89 on hard negatives. With no Indian positives, the first model ranked Indian partners worse than the baselines (MRR 0.129 vs 0.250). | Reported. The pre-declared revision (`results/rq2_revision_plan.md`) added experiments A and B; B (leave-one-source-out with Indian positives) reached MRR 0.283. All runs are kept in the report. |
| 44 | The audit threshold (max F1 at the training class balance) marks **48%** of the blocking candidates as confusable (4.62M pairs). The candidates are already similar-looking, and the training set has about 1 positive per 3 negatives. | Kept as declared. `results/rq1_cutoff_sensitivity.csv` gives the counts at 0.5, 0.7 and 0.9. Team decision 2026-10-18: the report leads with the tier counts and the 0.9 count, and includes the threshold curve (`results/figures/rq1_threshold_curve.png`). |
| 45 | 14 of the top-25 risk pairs are generic-named products from generic chains (Davaindia, Genericart, StayHappi, Danavish), e.g. "Davaindia Gliclazide+Metformin" vs "Davaindia Glipizide+Metformin". The parser keeps company + INN as the "stem". These are real generic-name confusions (sulfonylurea combinations), but not brand-name confusion. | Reported as found. Team decision 2026-10-18: reported in a separate audit section (`dawasafe.risk.audit_filters`: 860 generic-named stems); the main audit tables cover brand names only. |
| 46 | The Lancet same-name examples (Medzol, Flucor, Linamac) are not in the A-Z same-name table: A-Z lists only one drug for each name (midazolam, fluconazole, linagliptin). | Data limitation (A-Z is from about 2022); the same-name table covers only what A-Z contains. |
| 47 | Sensitivity of the top 25: changing the class-unknown weight leaves the top-25 list unchanged (25/25), but the runner-up scorer (FDA-style average) shares **0/25** pairs. | The top-25 list is scorer-dependent: many pairs score near 0.99 and the order among them is not stable. Report the tiers and counts rather than the exact order. |
| 48 | Telma MCT ER and Telma LNB ER (Glenmark) have unit compositions without telmisartan (chlorthalidone + metoprolol; cilnidipine + metoprolol). Likely a truncated or mis-parsed composition in the source. Found in the app revision (2026-10-20) because brand-extension alerts list these units. | Kept as published and shown as-is; needs a manual check against the A-Z rows. |
| 49 | **Opioid combinations are not flagged high-alert.** The ISMP item "opioids, all routes" has no example drug names, so `dawasafe.risk.high_alert` matches it only through the 250k action class. Combination products have no action class in the 250k join, so 1,132 of the 1,549 brand units with an opioid ingredient have no high-alert flag. Examples: paracetamol + tramadol (456 units), chlorpheniramine + codeine (139), and 173 single-ingredient tramadol units. Only 1 of 945 combination units is flagged. Found 2026-10-21: Dolo-T (paracetamol + tramadol) was shown as a soft "Check the suffix" note instead of an escalated warning. | **Fixed 2026-10-23 (matching bug, not a change to the danger rule).** `CLASS_INGREDIENTS` in `dawasafe.risk.high_alert` now lists the ingredients of the ISMP opioid class: every A-Z ingredient whose single-ingredient products already carry an opioid action class in the 250k table (buprenorphine, butorphanol, codeine, dextropropoxyphene, ethylmorphine, fentanyl, morphine, nalbuphine, pentazocine, pethidine, tapentadol, tramadol). Products containing one of them match "opioids" by ingredient, so combinations are flagged. Not added (no opioid action class in the 250k table): dextromethorphan, pholcodine, noscapine, loperamide, diphenoxylate, naloxone, naltrexone. Re-run: Phase 2 cleaning, Phase 3 labels, audit (`phase4_audit.py --relabel`: saved confusability scores kept, verified identical), alert index, Phase 5 eval, app data, paper material. Model, features (verified identical) and Phase 6 form pairs unchanged. **Before → after:** high-alert products 11,392 → 12,702 (opioid 604 → 1,914); brand units whose primary composition contains one of these opioids: 1,580, of which unflagged 1,159 → 0 (this count uses the Phase 3 unit profiles; the 1,132/1,549 above was counted differently); candidate pairs with a high-alert side 685,796 → 797,812; Critical pairs (brand names, declared threshold) 284,512 → 334,944, at 0.9 7,760 → 9,454; tiers High 2,683,432 → 2,642,435, Moderate 1,171,564 → 1,161,505; Critical-pair sides with opioids 20,660 → 78,778. Details: `results/paper/methods_notes.md` section 6a. |
| 50 | Ingredient spelling variant "paracetamol/acetaminophen" (252 units with tramadol alone) is not merged with "paracetamol" by the Phase 2 spelling map. These units' compositions do not compare equal to the "paracetamol + tramadol" units. | **Fixed 2026-10-23** together with row 49: `INGREDIENT_SYNONYMS` maps "paracetamol/acetaminophen" to "paracetamol" (275 products changed; distinct ingredient names 1,719 → 1,718; stems with more than one ingredient set 32,113 → 32,107; strict brand-extension stems 27,581 → 27,579; same-name brands 2,187 → 2,186). Stems and candidate pairs unchanged. |
| 51 | Re-running `scripts/phase2_extension_audit.py` after the row 50 fix redrew its 30-stem sample (the population lost 4 stems, so the seeded draw changed) and reported 5/30 confirmed, because the hand verdicts belong to the original 30 stems. | Fixed 2026-10-23: the script keeps the hand-checked sample (VERDICTS, in draw order) while all its stems remain in the population. The original sample and its 29/30 result are restored. |
| 52 | Other slash spellings in A-Z ingredient names that are one drug: "methylcobalamin/mecobalamin" (2 products), "ursodeoxycholic acid/ursodiol" (1), "human insulin/soluble insulin" (52), "insulin isophane/nph" (52). | **Fixed 2026-10-23 (team decision: exact synonyms only; insulin merged only within one type).** `INGREDIENT_SYNONYMS`: methylcobalamin/mecobalamin → methylcobalamin; ursodeoxycholic acid/ursodiol → ursodeoxycholic acid; human insulin/soluble insulin → human insulin (regular insulin, as in Actrapid / Huminsulin R); insulin isophane/nph → insulin isophane (NPH, as in Insulatard / Huminsulin N). The two insulin spellings occur only together, in 52 premix products (30/70, 50/50), which now read "human insulin + insulin isophane" and stay distinct from regular-only and NPH-only products; analogues untouched. **Before → after:** products changed 55; distinct ingredient names 1,718 → 1,714. Unchanged (verified): stems, candidate pairs, all 9.59M pair labels (composition relation and high-alert: 0 changed), high-alert products (12,702), extension audit, same-name tables (recomputed with the audit code: identical), so no `--relabel` was needed. |
| 53 | **App "Find pairs" table showed tiers from before the row 49 fix.** `data/processed/audit_pair_scores.parquet` still held `danger`, `risk` and `tier` columns written by an older audit run. `phase4_audit.py --relabel` read the whole file and wrote it back, so those derived columns stayed stale. All results tables were correct, because the audit recomputes tiers from the labels. `phase7_export_app_data.py`, however, copied the stale `tier`/`risk` into the app's pair table: 7,760 Critical at the strict cut-off instead of 9,454, and risk ordering without the opioid fix. Found 2026-10-24 while taking the light/dark screenshots. | **Fixed 2026-10-24.** The export recomputes danger, risk and tier from the current labels with `dawasafe.risk.danger` (as the audit does). `relabel_scores` now keeps only the saved scores and labels, so derived columns cannot go stale again. Re-exported: the app table has 9,454 Critical / 66,599 High / 62,320 Moderate (138,373 pairs), equal to `results/rq1_tier_counts.csv`. No reported result changes. |
