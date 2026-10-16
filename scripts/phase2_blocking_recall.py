"""Recompute blocking recall from the saved candidate_pairs.parquet (no re-blocking).

Use after the ground-truth test set changes (e.g. after merging quick_confirm.xlsx).

Run:  python scripts/phase2_blocking_recall.py
"""
import sys

from dawasafe.utils import paths

sys.path.insert(0, str(paths.ROOT / "scripts"))
import phase2_blocking  # noqa: E402

if __name__ == "__main__":
    phase2_blocking.main(recall_only=True)
