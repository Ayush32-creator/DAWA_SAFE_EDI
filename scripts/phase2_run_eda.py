"""Execute the Phase 2 EDA notebook in place (figures go to results/figures/).

Run:  python scripts/phase2_run_eda.py
"""
import sys

from dawasafe.utils import paths

sys.path.insert(0, str(paths.ROOT / "scripts"))
from run_notebook import run  # noqa: E402

if __name__ == "__main__":
    run(paths.ROOT / "notebooks" / "01_eda_brands.ipynb")
