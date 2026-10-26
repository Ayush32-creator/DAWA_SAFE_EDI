"""App view only: items visible per page in the prescription check, on the fresh printed test set.

Post-evaluation app change (2026-10-26): "Check the suffix" notes are shown as one collapsed line per
medicine instead of an open box listing every related product. This script counts what a user sees at a
glance on each page of the fresh set (data/prescriptions/real_v2/, the saved OCR output in
data/prescriptions/ocr_real_v2/), with the app's settings (BrandMatcher(app_rules=True), extensions and
composition lines on). It changes no metric: the fresh-set evaluation (results/phase6/real_rx_fresh_metrics.*)
was run once with the frozen app and is final.

Visible items per medicine:
    warnings        partner warnings (known confusion, possible confusion, escalated brand extension,
                    similar name different company) + the same-name warning, or the look-alike warning of a
                    medicine not in our data (as app/views/prescription.py n_warnings)
    open notes      before: every listed related product in the "Check the suffix" box, and every
                    "Similar name, different company" note; after: 1 collapsed line per medicine with
                    same-company notes + the "Similar name, different company" notes (still open)

"Before" is the frozen app (run this script with PYTHONPATH pointing at a checkout of commit 12b42d5's
src/, label "frozen"); "after" is the current code (label "current"). Each run appends its rows to
results/app_visible_items_fresh.csv (page counts only, no prescription text).

Run:  git worktree add <dir> 12b42d5
      PYTHONPATH=<dir>/src python scripts/app_visible_items.py --label frozen
      python scripts/app_visible_items.py --label current
      python scripts/app_visible_items.py --summary
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]     # this repo (dawasafe may be imported from another checkout)
OUT_NAME = "app_visible_items_fresh.csv"


def count(label: str) -> None:
    import dawasafe
    from dawasafe.rx.alerts import load_alert_index
    from dawasafe.rx.match import BrandMatcher
    from dawasafe.rx.pipeline import check_prescription
    print(f"dawasafe imported from {dawasafe.__file__}")
    stems = pd.read_parquet(ROOT / "data" / "processed" / "stems.parquet", columns=["stem"])["stem"].astype(str).tolist()
    index = load_alert_index(ROOT / "data" / "processed")
    matcher = BrandMatcher(stems, index.unit_suffixes(), index.stem_ingredients(), app_rules=True)
    ocr = ROOT / "data" / "prescriptions" / "ocr_real_v2"
    rows = []
    for eng in ("paddleocr", "tesseract"):
        for f in sorted((ocr / eng).glob("*.json")):
            segs = json.loads(f.read_text(encoding="utf-8"))["segments"]
            rep = check_prescription(segs, matcher, index, extensions=True, compositions=True)
            warn = notes_open = notes_collapsed = 0
            for r in rep.medicines:
                warn += int(bool(r.lookalikes)) if not r.found else len(r.warnings) + int(r.same_name_warning)
                same = [p for p in r.notes if not p.different_company]
                other = len(r.notes) - len(same)
                notes_open += len(r.notes)
                notes_collapsed += int(bool(same)) + other
            rows.append({"label": label, "engine": eng, "rx_id": f.stem, "medicines": len(rep.medicines),
                         "warnings": warn, "notes_open": notes_open, "notes_collapsed": notes_collapsed})
    out = ROOT / "results" / OUT_NAME
    old = pd.read_csv(out) if out.exists() else pd.DataFrame()
    if len(old):
        old = old[old.label != label]
    pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(out, index=False)
    print(f"{label}: {len(rows)} pages -> {out}")


def summary() -> None:
    d = pd.read_csv(ROOT / "results" / OUT_NAME)
    g = d.groupby(["engine", "label"])[["medicines", "warnings", "notes_open", "notes_collapsed"]].mean()
    print(g.round(2).to_markdown())


if __name__ == "__main__":
    if "--summary" in sys.argv:
        summary()
    else:
        count(sys.argv[sys.argv.index("--label") + 1])
