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
