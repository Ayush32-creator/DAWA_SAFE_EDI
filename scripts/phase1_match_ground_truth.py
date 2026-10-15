"""Phase 1, step 5: fill in_kaggle for every ground-truth brand.

Reads data/raw/LASA_ground_truth_pairs_new.xlsx (five source sheets) and
matches brand_a / brand_b to the A-Z table (exact, then fuzzy), with the
mohneesh7 table as a secondary exact check.

Output: data/ground_truth/ground_truth_matched.csv (one row per pair, all
published columns kept unchanged, match columns appended).

Run:  python scripts/phase1_match_ground_truth.py
"""
from __future__ import annotations

import pandas as pd

from dawasafe.data.ground_truth import KaggleIndex, load_ground_truth, match_ground_truth
from dawasafe.utils import paths


def main() -> None:
    gt = load_ground_truth()
    print(f"ground-truth pairs: {len(gt)}")
    az, imd = KaggleIndex.from_az(), KaggleIndex.from_imd()
    matched = match_ground_truth(gt, az, imd)

    paths.GROUND_TRUTH.mkdir(parents=True, exist_ok=True)
    out = paths.GROUND_TRUTH / "ground_truth_matched.csv"
    matched.to_csv(out, index=False)

    both = pd.concat([matched["in_kaggle_a"], matched["in_kaggle_b"]])
    print("brand-level status (A-Z):", both.value_counts().to_dict())
    conflicts = matched["composition_conflict_a"].sum() + matched["composition_conflict_b"].sum()
    print(f"name found but different composition: {conflicts}")
    imd_only = sum(((matched[f"in_kaggle_{s}"].isin(["needs_review", "not_found"]))
                    & (matched[f"in_imd_{s}"] == "exact")).sum() for s in "ab")
    print(f"not confidently in A-Z but exact in mohneesh7: {imd_only}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
