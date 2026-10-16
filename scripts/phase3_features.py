"""Phase 3: similarity features (and composition labels) for every candidate pair.

Input:  data/processed/stems.parquet, brands_clean.parquet, candidate_pairs.parquet
        data/ground_truth/ismp_high_alert.csv
Output: data/processed/pair_features.parquet   one row per candidate pair:
            identity  pair_type, stem_id_a, stem_id_b, variant_a, variant_b
            features  see dawasafe.features.pairwise.FEATURES (model inputs)
            labels    label_* (dawasafe.features.labels; NOT model inputs)
        data/processed/stem_profiles.parquet, unit_profiles.parquet  (composition profiles)
        data/processed/product_high_alert.parquet                    (id, high_alert item)
        results/phase3_features_summary.md

Pairs are processed in batches (BATCH rows) and appended to the parquet file,
so memory stays well under 1.5 GB.

Run:  python scripts/phase3_features.py
"""
from __future__ import annotations

import gc
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from dawasafe.features.labels import RELATIONS, build_profiles, pair_labels, product_high_alert
from dawasafe.features.pairwise import FEATURES, FeatureBuilder
from dawasafe.utils import paths

BATCH = 500_000
ID_COLS = ["pair_type", "stem_id_a", "stem_id_b", "variant_a", "variant_b"]


def main() -> None:
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)  # noqa: E731

    stems = pd.read_parquet(paths.PROCESSED / "stems.parquet", columns=["stem"])["stem"].astype(str).to_numpy()
    brands = pd.read_parquet(paths.PROCESSED / "brands_clean.parquet",
                             columns=["id", "stem", "variant", "is_junk", "is_exact_duplicate", "is_discontinued",
                                      "ingredients", "base_ingredients", "doses", "therapeutic_class",
                                      "action_class", "chemical_class", "form"])
    brands["high_alert"] = product_high_alert(brands)
    brands[["id", "high_alert"]].to_parquet(paths.PROCESSED / "product_high_alert.parquet", index=False)
    log(f"high-alert products: {(brands['high_alert'] != '').sum():,}")
    # keep only what the profiles need, as categories (this laptop has ~6 GB RAM)
    brands = brands.drop(columns=["id", "ingredients", "chemical_class", "form"])
    for c in ("stem", "variant", "base_ingredients", "doses", "therapeutic_class", "action_class", "high_alert"):
        brands[c] = brands[c].astype(str).astype("category")
    gc.collect()

    stem_prof = build_profiles(brands, ["stem"]).set_index("stem").reindex(stems).fillna(
        {"primary_ingredients": "", "primary_doses": "", "primary_class": "", "primary_action": "",
         "high_alert": "", "any_high_alert": False, "n_compositions": 0})
    unit_prof = build_profiles(brands, ["stem", "variant"])
    stem_prof.reset_index().to_parquet(paths.PROCESSED / "stem_profiles.parquet", index=False)
    unit_prof.to_parquet(paths.PROCESSED / "unit_profiles.parquet", index=False)
    unit_prof = unit_prof.set_index(["stem", "variant"])
    stem_prof = stem_prof.reset_index(drop=True)          # row i = stem id i
    del brands
    gc.collect()
    log(f"profiles: {len(stem_prof):,} stems, {len(unit_prof):,} units")

    fb = FeatureBuilder(stems)
    log("feature builder ready (per-stem codes, n-grams, encodings)")

    src = pq.ParquetFile(paths.PROCESSED / "candidate_pairs.parquet")
    writer = None
    n_done = 0
    rel_counts = pd.Series(0, index=RELATIONS)
    feat_sums = {}
    for batch in src.iter_batches(batch_size=BATCH, columns=ID_COLS):
        df = batch.to_pandas()
        for c in ("pair_type", "variant_a", "variant_b"):
            df[c] = df[c].astype(str)
        ia, ib = df["stem_id_a"].to_numpy(), df["stem_id_b"].to_numpy()
        feats = fb.compute(ia, ib, df["variant_a"].to_numpy(), df["variant_b"].to_numpy())

        # labels: stem profiles for cross-stem pairs, stem+variant profiles for extension pairs
        pa_ = stem_prof.iloc[ia].reset_index(drop=True)
        pb_ = stem_prof.iloc[ib].reset_index(drop=True)
        ext = (df["pair_type"] == "extension").to_numpy()
        if ext.any():
            ka = pd.MultiIndex.from_arrays([stems[ia[ext]], df.loc[ext, "variant_a"].to_numpy()])
            kb = pd.MultiIndex.from_arrays([stems[ib[ext]], df.loc[ext, "variant_b"].to_numpy()])
            ua = unit_prof.reindex(ka).reset_index(drop=True)
            ub = unit_prof.reindex(kb).reset_index(drop=True)
            idx = np.flatnonzero(ext)
            for col in pa_.columns:
                pa_.loc[idx, col] = ua[col].to_numpy()
                pb_.loc[idx, col] = ub[col].to_numpy()
            pa_, pb_ = pa_.fillna(""), pb_.fillna("")
        labels = pair_labels(pa_, pb_)

        out = pa.Table.from_pandas(df, preserve_index=False)
        for k in FEATURES:
            out = out.append_column(k, pa.array(feats[k]))
        for k, v in labels.items():
            out = out.append_column(k, pa.array(v.tolist() if v.dtype == object else v))
        if writer is None:
            writer = pq.ParquetWriter(paths.PROCESSED / "pair_features.parquet", out.schema)
        writer.write_table(out)

        rel_counts = rel_counts.add(pd.Series(labels["label_relation"]).value_counts(), fill_value=0)
        for k in FEATURES:
            feat_sums[k] = feat_sums.get(k, 0.0) + float(np.nansum(feats[k], dtype=np.float64))
        n_done += len(df)
        log(f"{n_done:,} / {src.metadata.num_rows:,} pairs")
    writer.close()

    lines = ["# Phase 3: Pair features summary", "",
             "Generated by `scripts/phase3_features.py`.", "",
             f"- Candidate pairs with features: **{n_done:,}**",
             f"- Features (model inputs): {len(FEATURES)}: " + ", ".join(FEATURES),
             f"- Runtime: {time.time() - t0:.0f} s", "",
             "## Composition relation of candidate pairs (label, not a model input)", "",
             rel_counts.astype(int).rename("pairs").to_frame().to_markdown(), "",
             "## Feature means over all candidate pairs", "",
             pd.Series({k: v / n_done for k, v in feat_sums.items()}).round(4).rename("mean").to_frame().to_markdown(),
             ""]
    (paths.RESULTS / "phase3_features_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
