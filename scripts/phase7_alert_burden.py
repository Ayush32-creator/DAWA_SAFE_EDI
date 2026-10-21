"""App revision 2026-10-21: alert burden of brand-extension notes on clean synthetic prescriptions.

How many clean synthetic prescriptions get at least one *warning* in the app, when brand
extensions are
  A  counted as warnings (the app as of commit 094db7b: every extension alert is a warning),
  B  shown as soft "Check the suffix" notes and not counted, except escalated ones (a
     high-alert drug added or a different therapeutic class): the app after this change.
For reference, C is the Phase 5 "after" policy (no brand-extension alerts at all); its numbers
are the ones reported in results/phase5_rx_metrics.md and are not changed by this script.

A warning = a known confusion, a possible confusion, an escalated brand extension or a
same-name warning. Text source: the printed medicine lines of every clean page ("perfect text",
no OCR), and PaddleOCR output on the clean benchmark pages where available. Pages are also split
into those with and without a brand from the verified Indian ground truth, as in Phase 5 (pages
without one give an upper bound on false alarms, not a false-alarm rate).

Synthetic pages only. Nothing is tuned on these pages.

Output: results/phase7_alert_burden.csv (the numbers are copied into results/app_revision_alert_check.md)
Run:    python scripts/phase7_alert_burden.py
"""
from __future__ import annotations

import json

import pandas as pd

from dawasafe.rx.alerts import load_alert_index
from dawasafe.rx.match import BrandMatcher
from dawasafe.rx.pipeline import check_prescription
from dawasafe.utils import paths

SYN = paths.DATA / "prescriptions" / "synthetic"
OCR_DIR = paths.DATA / "prescriptions" / "ocr"


def page_row(segments: list[dict], matcher: BrandMatcher, index) -> dict:
    ext = check_prescription(segments, matcher, index, extensions=True)
    p5 = check_prescription(segments, matcher, index, extensions=False)
    meds = ext.medicines
    return {"warn_counted": any(m.partners or m.same_name_warning for m in meds),           # A
            "warn_notes_not_counted": bool(ext.flagged),                                   # B
            "warn_phase5_policy": bool(p5.flagged),                                        # C
            "any_note": any(m.notes for m in meds),
            "any_escalated_extension": any(p.alert_type == "brand extension" and not p.note
                                           for m in meds for p in m.partners),
            "notes": sum(len(m.notes) for m in meds),
            "warnings": sum(len(m.warnings) + m.same_name_warning for m in meds)}


def main() -> None:
    stems = pd.read_parquet(paths.PROCESSED / "stems.parquet", columns=["stem"])["stem"].astype(str).tolist()
    index = load_alert_index(paths.PROCESSED)
    matcher = BrandMatcher(stems, index.unit_suffixes())
    man = pd.read_csv(SYN / "manifest.csv")
    rows = []
    for rid in sorted(man.rx_id):
        label = json.loads((SYN / f"{rid}.json").read_text(encoding="utf-8"))
        if label["difficulty"] != "clean":
            continue
        base = {"rx_id": rid, "known_lasa_brand": bool(label["expected_alerts"])}
        perfect = [{"text": m["line_text"]} for m in label["medicines"]]
        rows.append({"source": "perfect text (no OCR)", **base, **page_row(perfect, matcher, index)})
        f = OCR_DIR / "paddleocr" / f"{rid}.json"
        if f.exists():
            segs = json.loads(f.read_text(encoding="utf-8"))["segments"]
            rows.append({"source": "paddleocr (clean benchmark pages)", **base, **page_row(segs, matcher, index)})
    df = pd.DataFrame(rows)
    out = []
    for (src, grp), g in [((s, "all clean pages"), g) for s, g in df.groupby("source")] + \
            [((s, "with a known Indian LASA brand" if k else "without a known Indian LASA brand"), g)
             for (s, k), g in df.groupby(["source", "known_lasa_brand"])]:
        out.append({"source": src, "pages": grp, "n": len(g),
                    "share_warning_extensions_counted": g.warn_counted.mean(),
                    "share_warning_notes_not_counted": g.warn_notes_not_counted.mean(),
                    "share_warning_phase5_policy": g.warn_phase5_policy.mean(),
                    "share_with_a_note": g.any_note.mean(),
                    "share_with_escalated_extension": g.any_escalated_extension.mean(),
                    "warnings_per_page_notes_not_counted": g.warnings.mean(),
                    "notes_per_page": g.notes.mean()})
    res = pd.DataFrame(out)
    res.to_csv(paths.RESULTS / "phase7_alert_burden.csv", index=False)
    print(res.round(3).to_markdown(index=False))


if __name__ == "__main__":
    main()
