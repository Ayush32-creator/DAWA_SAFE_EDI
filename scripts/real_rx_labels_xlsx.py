"""Phase 6 prep: build the label workbook for the real printed prescriptions.

Input:  data/prescriptions/real/labels_draft.csv   draft medicine lines, read from the images by eye
        (vision), independent of the system under test: no OCR engine, no app pipeline and no brand
        database were used, so the labels can be used to evaluate them.
Output: data/prescriptions/real/labels.xlsx
        sheet "Labels": rx_id | type | line_no | brand_as_written | strength | form |
              ai_draft_confidence | verified_by | corrected_brand | corrected_strength | notes
              rows with ai_draft_confidence = low are highlighted yellow; verified_by and the
              corrected_ columns are left empty for the team.
        sheet "Instructions": how the team verifies the draft (two people per prescription).

data/ is git-ignored; only this script is committed. Do not run the prescription pipeline or any
evaluation on these images until the labels are verified (team decision, 2026-10-24).

Run:  python scripts/real_rx_labels_xlsx.py
"""
from __future__ import annotations

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from dawasafe.utils import paths

REAL = paths.ROOT / "data" / "prescriptions" / "real"
COLUMNS = ["rx_id", "type", "line_no", "brand_as_written", "strength", "form", "ai_draft_confidence",
           "verified_by", "corrected_brand", "corrected_strength", "notes"]
WIDTHS = {"rx_id": 10, "type": 9, "line_no": 8, "brand_as_written": 34, "strength": 16, "form": 18,
          "ai_draft_confidence": 12, "verified_by": 14, "corrected_brand": 24, "corrected_strength": 18, "notes": 70}
YELLOW = PatternFill("solid", start_color="FFFF00", end_color="FFFF00")

INSTRUCTIONS = [
    "How to verify the draft labels (real printed prescriptions)",
    "",
    "The rows in 'Labels' were drafted by reading each image by eye. They are a starting point, not ground truth.",
    "Rows highlighted yellow (ai_draft_confidence = low) are blurry, faded, struck through or otherwise uncertain: check them most carefully.",
    "",
    "For each prescription (rx_id):",
    "1. Open the image data/prescriptions/real/printed/<rx_id>.jpg at full size.",
    "2. Check every row against the image: brand name, strength and form, exactly as printed (keep misspellings as printed).",
    "3. If a value is wrong, write the correct value in corrected_brand or corrected_strength. Leave them empty if the draft is right. Do not overwrite brand_as_written or strength.",
    "4. If a medicine line is missing, add a new row with the same rx_id, the next line_no, type 'printed', and the values in the corrected_ columns; write 'added by <initials>' in notes.",
    "5. If a row is not a medicine line (advice, investigations, diet, a generic-name line under a brand), write 'remove' in notes. Do not delete the row.",
    "6. Rows marked HANDWRITTEN in notes are additions written by hand on a printed prescription. Decide as a team whether they stay in the printed set; write the decision in notes.",
    "7. Write your initials in verified_by. Two people check each prescription: the second person adds their initials after the first (e.g. 'AB, CD').",
    "8. If the two checkers disagree, discuss and record the agreed value; note the disagreement in notes.",
    "",
    "Rules:",
    "- List only the medicine lines. Not generic-name/composition lines under a brand, and not investigations or tests.",
    "- Do not look up or correct brand names from the DawaSafe app, its brand database or any OCR output: the labels must stay independent of the system being tested.",
    "- Do not add patient, doctor or hospital details anywhere in this file.",
    "- These labels are for research evaluation only; they are not medical advice.",
]


def main() -> None:
    d = pd.read_csv(REAL / "labels_draft.csv", dtype=str, keep_default_na=False)
    for c in COLUMNS:
        if c not in d:
            d[c] = ""
    d = d[COLUMNS]
    d["line_no"] = d["line_no"].astype(int)

    wb = Workbook()
    ws = wb.active
    ws.title = "Labels"
    ws.append(COLUMNS)
    for c in ws[1]:
        c.font = Font(bold=True)
    for row in d.itertuples(index=False):
        ws.append(list(row))
        if row.ai_draft_confidence == "low":
            for c in ws[ws.max_row]:
                c.fill = YELLOW
    for i, col in enumerate(COLUMNS, 1):
        ws.column_dimensions[get_column_letter(i)].width = WIDTHS[col]
    for r in ws.iter_rows(min_row=2):
        r[-1].alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions

    ins = wb.create_sheet("Instructions")
    for line in INSTRUCTIONS:
        ins.append([line])
    ins["A1"].font = Font(bold=True, size=13)
    ins.column_dimensions["A"].width = 140
    wb.save(REAL / "labels.xlsx")
    print(f"labels.xlsx: {len(d)} rows for {d.rx_id.nunique()} prescriptions; "
          f"low confidence {int((d.ai_draft_confidence == 'low').sum())}")


if __name__ == "__main__":
    main()
