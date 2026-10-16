"""Run every Phase 1 step in order.

Run:  python scripts/phase1_run_all.py
"""
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = [
    "phase1_profile_data.py",         # step 2: Kaggle profile report
    "phase1_parse_ismp_confused.py",  # step 3: ISMP confused names -> CSV
    "phase1_parse_ismp_high_alert.py",  # step 4: ISMP high-alert -> CSV
    "phase1_match_ground_truth.py",   # step 5: fill in_kaggle
    "phase1_build_test_sets.py",      # steps 6-7: test sets + report (applies review decisions if merged)
    "phase1_make_quick_confirm.py",   # quick confirmation sheet (never overwrites a ticked sheet)
]

if __name__ == "__main__":
    for step in STEPS:
        print(f"\n===== {step}")
        runpy.run_path(str(HERE / step), run_name="__main__")
