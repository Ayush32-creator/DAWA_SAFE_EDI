"""Phase 6 prep: build the label workbook for the real printed prescriptions.

Input:  data/prescriptions/real/labels_draft.csv   draft medicine lines, read from the images by eye
        (vision), independent of the system under test: no OCR engine, no app pipeline and no brand
        database were used, so the labels can be used to evaluate them.
Output: data/prescriptions/real/labels.xlsx
        sheet "Labels": rx_id | type | line_no | line_category | brand_as_written | strength | form |
              ai_draft_confidence | verified_by | corrected_brand | corrected_strength | notes
              rows with ai_draft_confidence = low, and every handwritten row (type = handwritten),
              are highlighted yellow: they all need human verification. verified_by and the
              corrected_ columns are left empty for the team.
        sheet "Instructions": how the team verifies the draft (two people per prescription).

line_category (team decision, 2026-10-24) decides which evaluation a line counts in:
    medicine          printed medicine line: all metrics
    handwritten_line  written by hand on a printed prescription: excluded from the printed OCR
                      metrics (there is no handwritten set and no typed-input test)
    non_medicine      e.g. sweetener or nutritional product: excluded from brand-match accuracy,
                      still counted for false alarms
    unreadable        marked by the team: excluded from accuracy
    struck_through    crossed out by the doctor (notes "struck through"): excluded from accuracy
Draft rows get a category from their notes ("HANDWRITTEN addition" -> handwritten_line, a note
starting "sweetener"/"nutritional product" -> non_medicine, a note starting "struck through"
-> struck_through, otherwise medicine); the team can change it and marks unreadable lines.

Once labels.xlsx exists it is the master copy (the team edits it): a re-run reads it, keeps every
cell and every team-added row, fills an empty line_category, and only appends draft rows that
are not in it yet. A dated backup is written before saving.

data/ is git-ignored; only this script is committed. Do not run the prescription pipeline or any
evaluation on these images until the labels are verified (team decision, 2026-10-24).

Fresh test set (team, 2026-10-26): --set real_v2 reads data/prescriptions/real_v2/labels_draft.csv
and writes data/prescriptions/real_v2/labels.xlsx with the same columns, categories and rules. The
v2 draft adds one kind of line the 39 did not have: medical devices and supplies on bills
(syringes, needles, catheters, lancets), drafted as non_medicine with a note starting
"medical device" for the team to confirm.

Run:  python scripts/real_rx_labels_xlsx.py
      python scripts/real_rx_labels_xlsx.py --set real_v2
"""
from __future__ import annotations

import argparse
import datetime
import shutil

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from dawasafe.utils import paths

SETS = {"real": paths.ROOT / "data" / "prescriptions" / "real",
        "real_v2": paths.ROOT / "data" / "prescriptions" / "real_v2"}
COLUMNS = ["rx_id", "type", "line_no", "line_category", "brand_as_written", "strength", "form",
           "ai_draft_confidence", "verified_by", "corrected_brand", "corrected_strength", "notes"]
CATEGORIES = ["medicine", "handwritten_line", "non_medicine", "unreadable", "struck_through"]
WIDTHS = {"rx_id": 10, "type": 9, "line_no": 8, "line_category": 17, "brand_as_written": 34, "strength": 16,
          "form": 18, "ai_draft_confidence": 12, "verified_by": 14, "corrected_brand": 24, "corrected_strength": 18,
          "notes": 70}
YELLOW = PatternFill("solid", start_color="FFFF00", end_color="FFFF00")

INSTRUCTIONS = [
    "How to verify the draft labels (real printed prescriptions)",
    "",
    "The rows in 'Labels' were drafted by reading each image by eye. They are a starting point, not ground truth.",
    "Rows highlighted yellow (ai_draft_confidence = low) are blurry, faded, struck through or otherwise uncertain: check them most carefully.",
    "Handwritten prescriptions (type = handwritten, images in data/prescriptions/real/handwritten/) are all highlighted: every one of their rows must be verified, whatever its draft confidence.",
    "",
    "For each prescription (rx_id):",
    "1. Open the image data/prescriptions/{folder}/printed/<rx_id>.jpg (or .jpeg; or handwritten/<rx_id>.jpg) at full size.",
    "2. Check every row against the image: brand name, strength and form, exactly as printed (keep misspellings as printed).",
    "3. If a value is wrong, write only the correct value in corrected_brand or corrected_strength (e.g. '20 mg'; leave it empty if there is no strength). Comments go in notes. Leave them empty if the draft is right. Do not overwrite brand_as_written or strength.",
    "4. If a medicine line is missing, add a new row with the same rx_id, the next line_no, type 'printed', a line_category, and the values in the corrected_ columns; write 'added by <initials>' in notes.",
    "5. If a row is not a medicine line at all (advice, investigations, diet, a generic-name line under a brand), write 'remove' in notes. Do not delete the row.",
    "6. Check line_category (dropdown) for every row:",
    "   medicine: a printed medicine line. Counts in all metrics.",
    "   handwritten_line: written by hand on a printed prescription. Excluded from the printed OCR metrics.",
    "   non_medicine: a sweetener or nutritional product, or a medical device/supply on a bill (syringe, needle, catheter, lancet): not a medicine. Excluded from brand-match accuracy, still counted for false alarms.",
    "   unreadable: the checkers cannot read the line with confidence. Excluded from accuracy. Use it instead of guessing.",
    "   struck_through: the whole line was crossed out by the doctor (write 'struck through' in notes). Excluded from accuracy. A line with only a few letters struck stays medicine.",
    "   Dose volumes written for syrups (e.g. '3 ML' per dose) are not product strengths: they go in notes and strength stays empty.",
    "7. Write your initials in verified_by. Two people check each prescription: the second person adds their initials after the first (e.g. 'AB, CD').",
    "8. If the two checkers disagree, discuss and record the agreed value; note the disagreement in notes.",
    "",
    "Rules:",
    "- List only the medicine lines. Not generic-name/composition lines under a brand, and not investigations or tests.",
    "- Do not look up or correct brand names from the DawaSafe app, its brand database or any OCR output: the labels must stay independent of the system being tested.",
    "- Do not add patient, doctor or hospital details anywhere in this file.",
    "- These labels are for research evaluation only; they are not medical advice.",
]


def category_from_notes(notes: str) -> str:
    """Starting line_category for a draft row, from the drafting notes."""
    n = notes.lower()
    if "handwritten addition" in n:
        return "handwritten_line"
    if n.startswith(("sweetener", "nutritional product", "medical device")):
        return "non_medicine"
    if n.startswith("struck through"):
        return "struck_through"
    return "medicine"


def _with_categories(d: pd.DataFrame) -> pd.DataFrame:
    for c in COLUMNS:
        if c not in d:
            d[c] = ""
    empty = d.line_category.str.strip() == ""
    d.loc[empty, "line_category"] = d.loc[empty, "notes"].map(category_from_notes)
    return d


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", choices=sorted(SETS), default="real",
                    help="real = the 39 printed prescriptions; real_v2 = the fresh test set")
    args = ap.parse_args()
    REAL = SETS[args.set]
    OUT = REAL / "labels.xlsx"
    draft = _with_categories(pd.read_csv(REAL / "labels_draft.csv", dtype=str, keep_default_na=False))
    added = 0
    if OUT.exists():           # the team's workbook is the master: keep it, append only new draft rows
        d = _with_categories(pd.read_excel(OUT, sheet_name="Labels", dtype=str).fillna(""))
        have = set(zip(d.rx_id, d.line_no.astype(str)))
        new = draft[[k not in have for k in zip(draft.rx_id, draft.line_no.astype(str))]]
        added = len(new)
        d = pd.concat([d, new], ignore_index=True)
        backup = OUT.with_name(f"labels_backup_{datetime.datetime.now():%Y-%m-%d_%H%M%S}.xlsx")
        shutil.copy2(OUT, backup)
    else:
        d = draft
    bad = sorted(set(d.line_category) - set(CATEGORIES))
    if bad:
        raise SystemExit(f"unknown line_category values: {bad}")
    d = d[COLUMNS].copy()
    d["line_no"] = d["line_no"].astype(float).astype(int)
    d = d.sort_values(["rx_id", "line_no"], kind="stable")

    wb = Workbook()
    ws = wb.active
    ws.title = "Labels"
    ws.append(COLUMNS)
    for c in ws[1]:
        c.font = Font(bold=True)
    for row in d.itertuples(index=False):
        ws.append([v if v != "" else None for v in row])
        if row.ai_draft_confidence == "low" or row.type == "handwritten":
            for c in ws[ws.max_row]:
                c.fill = YELLOW
    for i, col in enumerate(COLUMNS, 1):
        ws.column_dimensions[get_column_letter(i)].width = WIDTHS[col]
    for r in ws.iter_rows(min_row=2):
        r[-1].alignment = Alignment(wrap_text=True, vertical="top")
    cat = get_column_letter(COLUMNS.index("line_category") + 1)
    dv = DataValidation(type="list", formula1='"' + ",".join(CATEGORIES) + '"', allow_blank=False)
    dv.add(f"{cat}2:{cat}2000")
    ws.add_data_validation(dv)
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions

    ins = wb.create_sheet("Instructions")
    for line in INSTRUCTIONS:
        ins.append([line.replace("{folder}", args.set)])
    ins["A1"].font = Font(bold=True, size=13)
    ins.column_dimensions["A"].width = 140
    wb.save(OUT)
    counts = ", ".join(f"{k} {v}" for k, v in d.line_category.value_counts().reindex(CATEGORIES, fill_value=0).items())
    print(f"{args.set}/labels.xlsx: {len(d)} rows for {d.rx_id.nunique()} prescriptions ({added} new draft rows appended); "
          f"low confidence {int((d.ai_draft_confidence == 'low').sum())}; {counts}")


if __name__ == "__main__":
    main()
