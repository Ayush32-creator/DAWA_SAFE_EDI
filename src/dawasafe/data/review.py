"""Manual review sheets for ground-truth brands the matcher could not settle.

One row per brand that needs a human decision, in Indian-test pairs where
``any_needs_review`` is True. A brand needs review if:
- its match status is needs_review / not_found, or
- its name was found but A-Z lists a different drug (composition conflict), or
- it has a pending team correction (e.g. Clozine).

Reviewers fill these columns (the rest is context):
    decision_match               suggested_correct | candidate_1..candidate_5 |
                                 other_name | not_found
    decision_kaggle_name         exact A-Z product name, only for other_name
    decision_composition_source  published | kaggle | other   (which drug is right)
    decision_composition_text    the correct composition, only for 'other'
    reviewer                     reviewer's name
    review_notes                 free text

Workflow: scripts/phase1_make_review_sheets.py writes 4 .xlsx parts;
reviewers fill them in place; scripts/phase1_merge_review.py reads them back,
validates them, and rebuilds the test sets.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from dawasafe.data.ground_truth import KaggleIndex

N_CANDIDATES = 5
MATCH_CHOICES = (["suggested_correct"] + [f"candidate_{k}" for k in range(1, N_CANDIDATES + 1)]
                 + ["other_name", "not_found"])
COMPOSITION_CHOICES = ["published", "kaggle", "other"]
DECISION_COLS = ["decision_match", "decision_kaggle_name", "decision_composition_source",
                 "decision_composition_text", "reviewer", "review_notes"]
_CAND_RE = re.compile(r"^(.*) \((\d+)\)$")


def _review_reasons(row: dict, s: str) -> list[str]:
    reasons = []
    if row[f"in_kaggle_{s}"] in ("needs_review", "not_found"):
        reasons.append(f"no confident match ({row[f'in_kaggle_{s}']})")
    if bool(row[f"composition_conflict_{s}"]):
        reasons.append("name found but A-Z lists a different drug")
    if row.get(f"generic_corrected_status_{s}") == "pending_review":
        reasons.append(f"pending correction: {row[f'generic_corrected_{s}']}")
    return reasons


def _candidate_details(cands: str, index: KaggleIndex) -> list[tuple[str, str, str]]:
    """'key (score); ...' -> [(display text, product name, composition), ...]."""
    out = []
    if not isinstance(cands, str) or not cands:
        return out
    for part in cands.split("; "):
        m = _CAND_RE.match(part.strip())
        if not m:
            continue
        key, score = m.group(1), m.group(2)
        rows = index.rows_for(index.by_nonum[key])
        live = rows[~rows["discontinued"]]
        ex = (live if len(live) else rows)
        name = ex["name"].iloc[0]
        comps = "; ".join(sorted({" + ".join(i) for i in rows["ingredients"]}))
        disc = "" if len(live) else " [all discontinued]"
        out.append((f"{name} [score {score}] = {comps}{disc}", name, comps))
    return out


def build_review_rows(test: pd.DataFrame, index: KaggleIndex) -> pd.DataFrame:
    """Rows for every brand needing review in the given (Indian test) pairs."""
    recs = []
    for r in test[test["any_needs_review"]].to_dict("records"):
        for s, other in (("a", "b"), ("b", "a")):
            reasons = _review_reasons(r, s)
            if not reasons:
                continue
            cands = _candidate_details(r[f"fuzzy_candidates_{s}"], index)
            rec = {
                "review_id": f"{r['pair_id']}-{s}", "pair_id": r["pair_id"], "side": s,
                "sheet": r["sheet"], "brand": r[f"brand_{s}"],
                "published_generic": r[f"generic_{s}"],
                "partner_brand": r[f"brand_{other}"], "partner_generic": r[f"generic_{other}"],
                "why_review": "; ".join(reasons),
                "auto_status": r[f"in_kaggle_{s}"],
                "suggested_kaggle_name": r[f"kaggle_name_{s}"],
                "suggested_composition": r[f"kaggle_composition_{s}"],
                "az_compositions_under_this_name": r[f"kaggle_all_compositions_{s}"],
                "published_correction": r.get(f"generic_corrected_{s}", ""),
                "mohneesh7_match": r[f"imd_composition_{s}"] if r[f"in_imd_{s}"] == "exact" else "",
                "workbook_note": r["notes"],
            }
            for k in range(N_CANDIDATES):
                text, name, comp = cands[k] if k < len(cands) else ("", "", "")
                rec[f"candidate_{k + 1}"] = text
                rec[f"_cand{k + 1}_name"] = name      # hidden helper columns for the merge
                rec[f"_cand{k + 1}_composition"] = comp
            for c in DECISION_COLS:
                rec[c] = ""
            recs.append(rec)
    return pd.DataFrame(recs).fillna("")


def split_parts(rows: pd.DataFrame, n_parts: int = 4) -> list[pd.DataFrame]:
    """Split rows into n roughly equal parts, keeping both brands of a pair together.

    Greedy: pairs (largest first) go to the part with the fewest rows so far.
    """
    sizes = rows.groupby("pair_id", sort=False).size().sort_values(ascending=False, kind="stable")
    load, assign = [0] * n_parts, {}
    for pid, k in sizes.items():
        j = load.index(min(load))
        assign[pid] = j
        load[j] += k
    part = rows["pair_id"].map(assign)
    return [rows[part == j].reset_index(drop=True) for j in range(n_parts)]


def write_review_xlsx(df: pd.DataFrame, path: Path, part_no: int, n_parts: int) -> None:
    """Write one review part with dropdowns on the decision columns."""
    wb = Workbook()
    ws = wb.active
    ws.title = "review"
    cols = list(df.columns)
    ws.append(cols)
    for rec in df.itertuples(index=False):
        ws.append(list(rec))
    hdr_fill = PatternFill("solid", fgColor="DDDDDD")
    dec_fill = PatternFill("solid", fgColor="FFF2CC")
    for j, c in enumerate(cols, start=1):
        cell = ws.cell(row=1, column=j)
        cell.font = Font(bold=True)
        cell.fill = dec_fill if c in DECISION_COLS else hdr_fill
        letter = cell.column_letter
        width = 45 if c.startswith("candidate_") else 30 if c in ("why_review", "workbook_note") else 18
        ws.column_dimensions[letter].width = width
        if c.startswith("_cand"):
            ws.column_dimensions[letter].hidden = True
        for i in range(2, len(df) + 2):
            ws.cell(row=i, column=j).alignment = Alignment(wrap_text=True, vertical="top")
            if c in DECISION_COLS:
                ws.cell(row=i, column=j).fill = dec_fill
    last = len(df) + 1
    for col, choices in (("decision_match", MATCH_CHOICES),
                         ("decision_composition_source", COMPOSITION_CHOICES)):
        letter = ws.cell(row=1, column=cols.index(col) + 1).column_letter
        dv = DataValidation(type="list", formula1='"' + ",".join(choices) + '"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"{letter}2:{letter}{max(last, 2)}")
    ws.freeze_panes = "F2"

    help_ws = wb.create_sheet("instructions")
    for line in [
        f"DawaSafe ground-truth review, part {part_no} of {n_parts}",
        "",
        "Fill only the yellow columns. Do not edit or delete other columns or rows.",
        "decision_match: suggested_correct = the 'suggested_kaggle_name' is this brand;",
        "  candidate_N = candidate column N is this brand; other_name = write the exact A-Z",
        "  product name in decision_kaggle_name; not_found = the brand is not in A-Z.",
        "decision_composition_source: which drug is right for THIS brand in this pair:",
        "  published = the generic in the workbook; kaggle = the A-Z composition;",
        "  other = write it in decision_composition_text. Leave blank if there is no doubt.",
        "reviewer: your name (required for every row you decide).",
        "Leave a row blank if you cannot decide; it stays 'needs_review'.",
        "Check candidates on the A-Z data or a current Indian drug database. A similar name",
        "with a DIFFERENT drug is usually the look-alike partner, not this brand.",
    ]:
        help_ws.append([line])
    help_ws.column_dimensions["A"].width = 110
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


class ReviewError(ValueError):
    """A completed review sheet has invalid entries."""


def read_completed(files: list[Path], az_names: dict[str, str]) -> pd.DataFrame:
    """Read completed parts, validate them and resolve the chosen Kaggle product.

    ``az_names`` maps a lowercased A-Z product name to its composition string,
    used to check and resolve 'other_name' decisions.
    Returns one row per decided brand with resolved_kaggle_name/composition.
    Raises ReviewError listing every problem found.
    """
    frames = [pd.read_excel(f, sheet_name="review", dtype=str).fillna("").assign(_file=f.name) for f in files]
    df = pd.concat(frames, ignore_index=True)
    for c in DECISION_COLS:
        df[c] = df[c].astype(str).str.strip()
    problems = []
    dup = df["review_id"][df["review_id"].duplicated()]
    if len(dup):
        problems.append(f"review_id appears in more than one row/file: {sorted(set(dup))}")
    decided = df[(df["decision_match"] != "") | (df["decision_composition_source"] != "")].copy()
    res_name, res_comp = [], []
    for r in decided.to_dict("records"):  # not itertuples: it renames '_'-prefixed columns
        where = f"{r['_file']} {r['review_id']}"
        match, src = r["decision_match"], r["decision_composition_source"]
        if match and match not in MATCH_CHOICES:
            problems.append(f"{where}: decision_match '{match}' is not one of {MATCH_CHOICES}")
        if src and src not in COMPOSITION_CHOICES:
            problems.append(f"{where}: decision_composition_source '{src}' invalid")
        if src == "other" and not r["decision_composition_text"]:
            problems.append(f"{where}: composition 'other' needs decision_composition_text")
        if not r["reviewer"]:
            problems.append(f"{where}: reviewer name missing")
        name, comp = "", ""
        if match == "suggested_correct":
            name, comp = r["suggested_kaggle_name"], r["suggested_composition"]
            if not name:
                problems.append(f"{where}: suggested_correct chosen but there is no suggestion")
        elif match.startswith("candidate_"):
            k = match.split("_")[1]
            name, comp = r.get(f"_cand{k}_name", ""), r.get(f"_cand{k}_composition", "")
            if not name:
                problems.append(f"{where}: {match} is empty")
        elif match == "other_name":
            key = r["decision_kaggle_name"].lower().strip()
            if key not in az_names:
                problems.append(f"{where}: '{r['decision_kaggle_name']}' is not an exact A-Z product name")
            name, comp = r["decision_kaggle_name"], az_names.get(key, "")
        res_name.append(name)
        res_comp.append(comp)
    if problems:
        raise ReviewError("\n".join(problems))
    decided["resolved_kaggle_name"] = res_name
    decided["resolved_kaggle_composition"] = res_comp
    keep = ["review_id", "pair_id", "side", "brand", "decision_match", "resolved_kaggle_name",
            "resolved_kaggle_composition", "decision_composition_source", "decision_composition_text",
            "reviewer", "review_notes", "_file"]
    return decided[keep].reset_index(drop=True)
