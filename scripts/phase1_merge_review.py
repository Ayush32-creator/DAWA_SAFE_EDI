"""Phase 1 review: merge the ticked quick confirmation sheet back into the ground truth.

Reads data/ground_truth/review/quick_confirm.xlsx, writes
data/ground_truth/review_decisions.csv, rebuilds the test sets and the
Phase 1 report, then recomputes blocking recall from the saved candidates.

    match row, Yes  -> the guessed product is the brand (reviewed_match)
    match row, No   -> not found (reviewed_not_found); "not found" rows -> not found
    correction row  -> Yes: corrected composition; No: published composition
    blank           -> unchanged

Nothing in ground_truth_matched.csv (the automated match) is overwritten.

Run:  python scripts/phase1_merge_review.py
"""
from __future__ import annotations

import sys

from dawasafe.data.review import ReviewError, read_quick_confirm
from dawasafe.utils import paths

sys.path.insert(0, str(paths.ROOT / "scripts"))
import phase1_build_test_sets  # noqa: E402
import phase2_blocking  # noqa: E402

SHEET = paths.GROUND_TRUTH / "review" / "quick_confirm.xlsx"


def main() -> None:
    if not SHEET.exists():
        sys.exit(f"{SHEET} not found; run phase1_make_quick_confirm.py first")
    try:
        decisions = read_quick_confirm(SHEET)
    except ReviewError as e:
        sys.exit(f"{SHEET.name} has problems, nothing merged:\n{e}")
    out = paths.GROUND_TRUTH / "review_decisions.csv"
    decisions.to_csv(out, index=False)
    print(f"ticked rows: {len(decisions)}; wrote {out}")
    if len(decisions):
        print(decisions.groupby(["confirm", "decision_match"], dropna=False).size().to_string())
    phase1_build_test_sets.main()
    if (paths.PROCESSED / "candidate_pairs.parquet").exists():
        phase2_blocking.main(recall_only=True)
    else:
        print("candidate_pairs.parquet not found; run scripts/phase2_blocking.py to compute recall")


if __name__ == "__main__":
    main()
