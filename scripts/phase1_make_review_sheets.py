"""Phase 1 review: write the manual review sheets (4 parts).

Output: data/ground_truth/review/review_part{1..4}.xlsx

Existing parts that already contain decisions are never overwritten (the
script stops instead). Use --force only to discard an unfilled set.

Run:  python scripts/phase1_make_review_sheets.py [--force]
"""
from __future__ import annotations

import sys

import pandas as pd

from dawasafe.data.ground_truth import KaggleIndex
from dawasafe.data.review import (DECISION_COLS, build_review_rows, split_parts,
                                  write_review_xlsx)
from dawasafe.data.test_sets import build_test_sets
from dawasafe.utils import paths

N_PARTS = 4
REVIEW_DIR = paths.GROUND_TRUTH / "review"


def _has_decisions(path) -> bool:
    df = pd.read_excel(path, sheet_name="review", dtype=str).fillna("")
    return bool((df[[c for c in DECISION_COLS if c in df.columns]] != "").any().any())


def main(force: bool = False) -> None:
    existing = sorted(REVIEW_DIR.glob("review_part*.xlsx"))
    filled = [p.name for p in existing if _has_decisions(p)]
    if filled and not force:
        print(f"review sheets already contain decisions ({', '.join(filled)}); not overwriting.")
        return
    if existing and not force:
        print(f"review sheets already exist in {REVIEW_DIR}; use --force to regenerate.")
        return

    matched = pd.read_csv(paths.GROUND_TRUTH / "ground_truth_matched.csv")
    test = build_test_sets(matched)["indian_test"]
    rows = build_review_rows(test, KaggleIndex.from_az())
    parts = split_parts(rows, N_PARTS)
    for i, part in enumerate(parts, start=1):
        write_review_xlsx(part, REVIEW_DIR / f"review_part{i}.xlsx", i, N_PARTS)
    print(f"pairs needing review: {rows['pair_id'].nunique()}, brand rows: {len(rows)}")
    print("rows per part:", [len(p) for p in parts], " pairs per part:", [p['pair_id'].nunique() for p in parts])
    print(f"wrote {N_PARTS} parts to {REVIEW_DIR}")


if __name__ == "__main__":
    main(force="--force" in sys.argv)
