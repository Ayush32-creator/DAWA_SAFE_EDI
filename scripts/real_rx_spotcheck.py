"""Phase 6 prep: random spot-check of the high-confidence label rows (real printed prescriptions).

Only the 32 low-confidence rows were verified individually (by one team member). To estimate the
error rate of the other rows, 30 high-confidence rows are drawn at random (seed 42) and checked by
a team member against the images.

Input:  data/prescriptions/real/labels.xlsx          the master label workbook
Output: data/prescriptions/real/label_spotcheck.xlsx
        rx_id | line_no | brand_as_written | strength | correct (yes/no) | correct_brand |
        correct_strength | checked_by | notes
        The checker fills the last five columns: correct = yes if brand and strength match the
        image exactly as printed; otherwise no, with the printed values in correct_brand /
        correct_strength. A strength cell left empty in the draft is correct only if nothing is
        printed.

The sample is drawn once; re-running with the same workbook gives the same rows. It refuses to
overwrite a spot-check file that already has answers.

Run:  python scripts/real_rx_spotcheck.py
"""
from __future__ import annotations

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from dawasafe.utils import paths

REAL = paths.ROOT / "data" / "prescriptions" / "real"
OUT = REAL / "label_spotcheck.xlsx"
SEED, N = 42, 30
SHOWN = ["rx_id", "line_no", "brand_as_written", "strength"]
TO_FILL = ["correct", "correct_brand", "correct_strength", "checked_by", "notes"]
WIDTHS = [10, 8, 34, 16, 10, 24, 18, 12, 50]


def draw(labels: pd.DataFrame) -> pd.DataFrame:
    """N random high-confidence rows (seed 42), in rx_id / line_no order."""
    high = labels[labels.ai_draft_confidence == "high"].copy()
    high["line_no"] = high.line_no.astype(float).astype(int)
    high = high.sort_values(["rx_id", "line_no"]).reset_index(drop=True)
    return high.sample(N, random_state=SEED).sort_values(["rx_id", "line_no"])[SHOWN]


def main() -> None:
    if OUT.exists():
        done = pd.read_excel(OUT, dtype=str)
        if done[TO_FILL].notna().any().any():
            raise SystemExit(f"{OUT.name} already has answers; not overwritten")
    s = draw(pd.read_excel(REAL / "labels.xlsx", sheet_name="Labels", dtype=str).fillna(""))
    wb = Workbook()
    ws = wb.active
    ws.title = "Spot-check"
    ws.append(SHOWN + TO_FILL)
    for c in ws[1]:
        c.font = Font(bold=True)
    for row in s.itertuples(index=False):
        ws.append([v if v != "" else None for v in row])
    for i, w in enumerate(WIDTHS, 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    dv = DataValidation(type="list", formula1='"yes,no"', allow_blank=True)
    dv.add(f"E2:E{N + 1}")
    ws.add_data_validation(dv)
    ws.freeze_panes = "A2"
    ins = wb.create_sheet("Instructions")
    for line in [
        "Spot-check of 30 random high-confidence label rows (seed 42)",
        "",
        "For each row, open data/prescriptions/real/printed/<rx_id>.jpg and find the line (line_no counts medicine lines from the top).",
        "correct = yes if brand_as_written and strength match the image exactly as printed (misspellings kept); otherwise no.",
        "If no, write the printed values in correct_brand and/or correct_strength (values only, e.g. '20 mg'; 'none' if no strength is printed).",
        "An empty strength is correct only if no strength is printed on that line.",
        "Write your initials in checked_by. Comments go in notes.",
        "Do not use the DawaSafe app, its brand database or any OCR output while checking.",
    ]:
        ins.append([line])
    ins["A1"].font = Font(bold=True, size=13)
    ins.column_dimensions["A"].width = 130
    wb.save(OUT)
    print(f"{OUT.name}: {len(s)} rows from {s.rx_id.nunique()} prescriptions")


if __name__ == "__main__":
    main()
