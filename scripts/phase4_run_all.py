"""Run all of Phase 4 in order.

1. phase4_training_data.py  training pairs (ISMP positives; ISMP-name and Indian negatives)
2. phase4_train.py          original models + grouped CV + shortcut checks
3. phase4_evaluate.py       original run on the 161 Indian test pairs (RQ2, RQ3, SHAP)
4. phase4_revision.py       pre-declared experiments A and B; audit scorer choice
5. phase4_audit.py          market audit (RQ1, RQ4) and same-name table

Run:  python scripts/phase4_run_all.py
"""
from __future__ import annotations

import sys

from dawasafe.utils import paths

sys.path.insert(0, str(paths.ROOT / "scripts"))
import phase4_audit  # noqa: E402
import phase4_evaluate  # noqa: E402
import phase4_revision  # noqa: E402
import phase4_train  # noqa: E402
import phase4_training_data  # noqa: E402

if __name__ == "__main__":
    for step in (phase4_training_data, phase4_train, phase4_evaluate, phase4_revision, phase4_audit):
        print(f"\n===== {step.__name__} =====", flush=True)
        step.main()
