"""Execute a notebook in place (figures go to results/figures/).

Run:  python scripts/run_notebook.py notebooks/02_feature_distributions.ipynb
"""
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

from dawasafe.utils import paths


def run(nb_path: Path) -> None:
    nb = nbformat.read(nb_path, as_version=4)
    NotebookClient(nb, timeout=1800, kernel_name="python3",
                   resources={"metadata": {"path": str(paths.ROOT / "notebooks")}}).execute()
    nbformat.write(nb, nb_path)
    print(f"executed {nb_path}")


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
