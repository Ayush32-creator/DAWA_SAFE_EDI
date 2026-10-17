# RQ2 revision plan (pre-declared, 2026-10-18)

**This plan was designed *after* seeing the first Indian test results** (`results/rq2_report.md`, commit d19964f). In that run, the trained models ranked partners worse than simple baselines. LightGBM had MRR 0.129, against 0.250 for the FDA-style average and 0.183 for Levenshtein.

The suspected cause: there are no Indian positives in training, so the Indian negatives teach the model that "Indian-catalogue-looking pairs are not confused". The style probe AUC is 0.72 on random negatives and 0.89 on hard negatives.

The plan is written and committed before either experiment is run. Each experiment runs **once**, and **no model changes follow it**. The original results stay in the report and are not replaced. Team decision of 2026-10-18.

## Unchanged from the original run

- The 32 features, and the ablation that drops the 14 `ind_*` features (18 features left).
- The fixed hyperparameters (`dawasafe.models.train`: LGBM_PARAMS, LR_PARAMS) and seed 42.
- ISMP positives (511) and ISMP negatives (`ismp_random` 511, `ismp_hard` 511), taken from `data/processed/phase4_train_pairs.parquet`.
- The evaluation code (`dawasafe.models.evaluate`):
  - the same 322 ranking queries and distractor lists;
  - the same hard and random negatives for ROC-AUC and PR-AUC;
  - bootstrap over test pairs.

## Experiment A: ISMP-only training with monotone constraints

- **Training:** ISMP positives against ISMP negatives only. The Indian negatives (`indian_random`, `indian_hard`) are removed.
- **LightGBM monotone constraints:**
  - +1 (more similar is never less confusable) for every similarity feature: lev, dl, jw, lcs, dice2, dice3, prefix, suffix, soundex_eq, metaphone_eq, nysiis_eq, metaphone_sim, nysiis_sim, their `ind_` versions, and hw;
  - −1 for len_diff and ind_len_diff;
  - 0 (unconstrained) for same_stem, variant_differs and suffix_extension.
- Logistic Regression is trained on the same ISMP-only data without constraints.
- The P/R/F1 threshold is the out-of-fold max-F1 threshold from 5-fold grouped cross-validation on A's training data.
- A is scored on all 161 Indian test pairs.

## Experiment B: leave-one-source-out cross-validation over the Indian pairs

- **Folds:** Medindia_2016 (37 pairs), Wal_2010 (29), Paramathma_2015 (55), and Hospital_List + Lancet_2024 (39 + 1 = 40).
- **Training for each held-out fold:**
  - positives: the 511 ISMP positives plus the Indian test pairs of the *other three* folds, with features from their published brand names;
  - negatives: ISMP negatives (`ismp_random` and `ismp_hard`) plus the Indian hard negatives (`indian_hard`, 511). No Indian random negatives are used.
- **Exclusions:**
  - every pair of the held-out fold, in both orders, is removed from all training sets, including other-fold positives that repeat a held-out pair across sources;
  - the Indian hard negatives already exclude every negative that touches a test-brand stem.
- **Settings:** the same features, hyperparameters and monotone constraints as A, with no tuning on any fold.
- **Scoring:** each held-out fold is scored by the model that did not see it. The ranking lists and negatives of that fold's queries are used, and results are pooled over the four folds. Each of the 161 pairs is scored exactly once.
- No P/R/F1 is reported for B; it needs no threshold.

## Reporting

One table holds the original run, A, B and all baselines:
- **Baselines:** Levenshtein, Jaro-Winkler, Soundex match, Metaphone match, Metaphone code similarity, FDA-style average.
- **Columns:** MRR (95% CI), Recall@1/5/10/20, and ROC-AUC and PR-AUC against hard and against random negatives.
- **Subsets:** all 161 pairs, and the 152 pairs left without the 9 same-drug pairs.

The RQ3 ablation (with vs without `ind_*`) is reported for both A and B, on all pairs and on the RQ3 subset, as a paired bootstrap of per-pair reciprocal rank.

## Audit scorer choice (fixed before seeing A and B)

- **Eligible:** the six baselines, B Logistic Regression and B LightGBM. Only the full 32-feature models are eligible, not the ablations.
- **Chosen:** the eligible scorer with the highest pooled leave-one-source-out MRR over all 161 pairs. For baselines, this is simply their MRR on the 161 pairs, since they need no training.
- **If a B model is chosen:** the audit model is the B configuration retrained on all ISMP data plus all 161 Indian pairs. The leave-one-source-out result is its performance estimate. Its confusability threshold is the out-of-fold max-F1 threshold from 5-fold grouped CV on that training set.
- **If a baseline is chosen:** it is calibrated to 0–1 with a logistic fit (score → label) on the same full B training set, and its threshold is chosen the same way.
- **Runner-up audit (sensitivity check):**
  - if a B model is chosen, the runner-up is the best baseline;
  - if a baseline is chosen, it is B LightGBM.
- **Reported:** change in tier counts, and overlap of the top-25 lists.

## Danger tiers (fixed before the audit; written to `config/danger.json`)

**Danger level by composition relation** (`risk = confusability × danger`):

| Relation | Danger | Level |
|---|---|---|
| same_composition | 0.1 | low |
| same_ingredients_diff_dose | 0.4 | medium |
| diff_ingredients_same_class | 0.6 | medium-high |
| diff_ingredients_class_unknown | 0.7 | between medium-high and high (team decision; labelled "class unknown") |
| different_class | 0.8 | high |
| either drug high-alert (ISMP), unless the composition is the same | 1.0 | highest |

**Tiers.** A pair is *confusable* if its calibrated confusability is at or above the chosen scorer's threshold. Confusable pairs are tiered by their danger level:

| Tier | Danger level |
|---|---|
| 🔴 Critical | ≥ 1.0 |
| 🟠 High | ≥ 0.7 |
| 🟡 Moderate | ≥ 0.35 |
| 🟢 Low | otherwise |

Non-confusable pairs are 🟢 Low. Within a tier, pairs are ranked by risk; the top-25 list is the 25 highest-risk confusable pairs.

**Class-unknown sensitivity check (team decision):**
- danger 0.4, i.e. medium → 🟡 Moderate;
- danger 0.8, i.e. high → 🟠 High;
- versus the main setting, 0.7 → 🟠 High.

The report shows tier counts and top-25 overlap for each setting.
