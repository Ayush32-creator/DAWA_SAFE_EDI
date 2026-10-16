"""Phase 1 review: write the quick confirmation sheet.

One row per needs_review brand in the Indian test set (best guess + reason),
plus pending-correction rows; the team ticks Yes/No.

Output: data/ground_truth/review/quick_confirm.xlsx
        (never overwritten once any row is ticked; --force regenerates an unticked sheet)

Run:  python scripts/phase1_make_quick_confirm.py [--force]
"""
from __future__ import annotations

import sys

import pandas as pd

from dawasafe.data.ground_truth import KaggleIndex
from dawasafe.data.review import NOT_FOUND, build_quick_confirm, has_ticks, write_quick_confirm
from dawasafe.data.test_sets import build_test_sets
from dawasafe.utils import paths

OUT = paths.GROUND_TRUTH / "review" / "quick_confirm.xlsx"


def main(force: bool = False) -> None:
    if OUT.exists():
        if has_ticks(OUT):
            print(f"{OUT.name} already has ticked rows; not overwriting.")
            return
        if not force:
            print(f"{OUT.name} already exists; use --force to regenerate it.")
            return
    matched = pd.read_csv(paths.GROUND_TRUTH / "ground_truth_matched.csv")
    test = build_test_sets(matched)["indian_test"]       # automated matches only, no decisions
    rows = build_quick_confirm(test, KaggleIndex.from_az())
    write_quick_confirm(rows, OUT)
    m = rows[rows["kind"] == "match"]
    print(f"rows: {len(rows)} ({len(m)} brands, {len(rows) - len(m)} correction rows)")
    print(f"best guess is a product: {(m['best_guess'] != NOT_FOUND).sum()}  "
          f"(A-Z {(m['guess_source'] == 'A-Z').sum()}, mohneesh7 {(m['guess_source'] == 'mohneesh7').sum()}); "
          f"not found: {(m['best_guess'] == NOT_FOUND).sum()}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main(force="--force" in sys.argv)
