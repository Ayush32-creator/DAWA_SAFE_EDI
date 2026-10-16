"""Run every Phase 2 step in order (cleaning, blocking + recall, EDA notebook).

Run:  python scripts/phase2_run_all.py
"""
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = [
    "phase2_clean.py",           # brands_clean.parquet, stems.parquet
    "phase2_blocking.py",        # candidate_pairs.parquet, blocking recall
    "phase2_stem_audit.py",      # 30-sample parser audit
    "phase2_run_eda.py",         # executes notebooks/01_eda_brands.ipynb
]

if __name__ == "__main__":
    for step in STEPS:
        print(f"\n===== {step}")
        runpy.run_path(str(HERE / step), run_name="__main__")
