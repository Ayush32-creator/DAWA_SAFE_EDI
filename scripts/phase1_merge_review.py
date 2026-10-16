"""Phase 1 review: merge the completed review sheets back into the ground truth.

Reads data/ground_truth/review/review_part*.xlsx (filled in place by the
team), validates every decided row, writes
data/ground_truth/review_decisions.csv, then rebuilds the test sets and the
report with the decisions applied. Rows left blank stay 'needs_review'.
Nothing in ground_truth_matched.csv (the automated match) is overwritten.

Run:  python scripts/phase1_merge_review.py
"""
from __future__ import annotations

import sys

import pandas as pd

from dawasafe.data.review import ReviewError, read_completed
from dawasafe.utils import paths

sys.path.insert(0, str(paths.ROOT / "scripts"))
import phase1_build_test_sets  # noqa: E402

REVIEW_DIR = paths.GROUND_TRUTH / "review"


def _az_name_map() -> dict[str, str]:
    az = pd.read_csv(paths.AZ_CSV, usecols=["name", "short_composition1", "short_composition2"])
    comp = (az["short_composition1"].fillna("") + " + " + az["short_composition2"].fillna("")).str.strip(" +")
    return dict(zip(az["name"].str.lower().str.strip(), comp))


def main() -> None:
    files = sorted(REVIEW_DIR.glob("review_part*.xlsx"))
    if not files:
        sys.exit(f"no review sheets in {REVIEW_DIR}; run phase1_make_review_sheets.py first")
    try:
        decisions = read_completed(files, _az_name_map())
    except ReviewError as e:
        sys.exit(f"review sheets have problems, nothing merged:\n{e}")
    out = paths.GROUND_TRUTH / "review_decisions.csv"
    decisions.to_csv(out, index=False)
    total = sum(len(pd.read_excel(f, sheet_name="review")) for f in files)
    print(f"decided {len(decisions)} of {total} review rows; wrote {out}")
    print(decisions["decision_match"].value_counts().to_string())
    phase1_build_test_sets.main()


if __name__ == "__main__":
    main()
