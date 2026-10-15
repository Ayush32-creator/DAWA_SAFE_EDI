"""Split the matched ground truth into the evaluation sets (CLAUDE.md, Phase 1 step 6).

Rules, applied to every pair:
- ``likely_us_brand == Yes``        -> excluded from the Indian name test
- ``use_for == Packaging only``     -> excluded (names are not similar; a
                                       reported limitation)
- ``use_for == Strength confusion`` -> excluded; goes to strength_pairs
- identical brand names             -> excluded; goes to same_name_pairs
  (same normalised name key on both sides, e.g. Medzol/Medzol, Oceph/Oceph)

Everything else is the Indian name test set. A pair can have several
exclusion reasons; all are recorded in ``exclusion_reasons``.
"""
from __future__ import annotations

import pandas as pd

from dawasafe.data.normalize import key_alnum

FOUND = {"exact", "fuzzy", "generic_name"}


def _is_yes(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str).str.strip().str.lower().eq("yes")


def identical_name(brand_a: str, brand_b: str) -> bool:
    """True if two brand names are the same after normalisation (case, hyphens, forms, strengths)."""
    return key_alnum(brand_a) == key_alnum(brand_b)


def build_test_sets(matched: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return {'indian_test', 'strength', 'same_name', 'excluded', 'all'} tables."""
    df = matched.copy()
    use_for = df["use_for"].fillna("").str.strip()
    df["is_same_name"] = [identical_name(a, b) for a, b in zip(df.brand_a, df.brand_b)]
    df["is_strength"] = use_for.eq("Strength confusion")
    flags = {
        "likely_us_brand": _is_yes(df["likely_us_brand"]),
        "packaging_only": use_for.eq("Packaging only"),
        "strength_confusion": df["is_strength"],
        "identical_name": df["is_same_name"] & ~df["is_strength"],
    }
    df["exclusion_reasons"] = [
        "; ".join(name for name, f in flags.items() if f.iloc[i]) for i in range(len(df))
    ]
    df["both_found_in_kaggle"] = df["in_kaggle_a"].isin(FOUND) & df["in_kaggle_b"].isin(FOUND)
    df["any_needs_review"] = (df["in_kaggle_a"].isin({"needs_review", "not_found"})
                              | df["in_kaggle_b"].isin({"needs_review", "not_found"})
                              | df["composition_conflict_a"].astype(bool)
                              | df["composition_conflict_b"].astype(bool))
    return {
        "all": df,
        "indian_test": df[df["exclusion_reasons"] == ""].reset_index(drop=True),
        "strength": df[df["is_strength"]].reset_index(drop=True),
        "same_name": df[flags["identical_name"]].reset_index(drop=True),
        "excluded": df[df["exclusion_reasons"] != ""].reset_index(drop=True),
    }
