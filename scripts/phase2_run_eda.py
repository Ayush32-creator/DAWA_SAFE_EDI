"""Execute the Phase 2 EDA notebook in place (figures go to results/figures/).

Run:  python scripts/phase2_run_eda.py
"""
import nbformat
from nbclient import NotebookClient

from dawasafe.utils import paths

NB = paths.ROOT / "notebooks" / "01_eda_brands.ipynb"

if __name__ == "__main__":
    nb = nbformat.read(NB, as_version=4)
    NotebookClient(nb, timeout=900, kernel_name="python3",
                   resources={"metadata": {"path": str(paths.ROOT / "notebooks")}}).execute()
    nbformat.write(nb, NB)
    print(f"executed {NB}")
