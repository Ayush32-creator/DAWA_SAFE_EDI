"""Run every Phase 3 step in order (pair features + labels, feature-distribution notebook).

Run:  python scripts/phase3_run_all.py
"""
import sys

from dawasafe.utils import paths

sys.path.insert(0, str(paths.ROOT / "scripts"))
import phase3_features  # noqa: E402
from run_notebook import run  # noqa: E402

if __name__ == "__main__":
    phase3_features.main()
    run(paths.ROOT / "notebooks" / "02_feature_distributions.ipynb")
