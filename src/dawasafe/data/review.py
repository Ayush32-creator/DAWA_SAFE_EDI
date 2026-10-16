"""Quick confirmation sheet for ground-truth brands the matcher could not settle.

The team decided against a full manual review. Instead, for every brand in
the Indian test set whose match is still ``needs_review`` (or ``not_found``),
we pre-fill one best guess with a one-line reason, and the team only ticks
Yes/No. One extra row asks the team to confirm the pending Clozine correction.

Best-guess rules (first that applies):
1. exact name in the mohneesh7 table, with a composition that agrees with the
   published generic (or no published generic)        -> that product
2. a similar A-Z name (fuzzy >= GUESS_MIN_SCORE) whose drug agrees with the
   published generic                                  -> best such candidate
3. no published generic ('(verify)'): a candidate with the same brand stem, or
   a very close spelling (>= GUESS_CLOSE_SCORE, same first letter)
                                                       -> that candidate
4. otherwise                                           -> "not found"

Merge rules (scripts/phase1_merge_review.py):
- match row, Yes   -> the guessed product is the brand (in_kaggle = reviewed_match)
- match row, No    -> not found
- "not found" row, Yes or No -> not found
- correction row, Yes -> use the corrected composition; No -> keep the published one
- blank            -> unchanged (stays needs_review)
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from dawasafe.data.brand_parser import parse_name
from dawasafe.data.ground_truth import _AGREE_RANK, KaggleIndex, _best_group, composition_agreement
from dawasafe.data.normalize import key_nonum, parse_gt_generic
from dawasafe.data.test_sets import PENDING_CORRECTIONS

GUESS_MIN_SCORE = 75     # fuzzy score needed when the drug also agrees
GUESS_CLOSE_SCORE = 88   # fuzzy score needed when the drug cannot be checked
NOT_FOUND = "not found"
_CAND_RE = re.compile(r"^(.*) \((\d+)\)$")
SHEET_COLS = ["confirm_id", "kind", "pair_id", "side", "brand", "published_generic", "partner_brand",
              "best_guess", "guess_composition", "guess_source", "reason", "confirm", "notes"]
DECISION_COLS = ["pair_id", "side", "decision_match", "resolved_kaggle_name", "resolved_kaggle_composition",
                 "resolved_source", "decision_composition_source", "decision_composition_text",
                 "reviewer", "confirm_id", "confirm"]


class ReviewError(ValueError):
    """The quick-confirm sheet has invalid entries."""


def _candidates(cands: str) -> list[tuple[str, float]]:
    """Parse 'key (score); key (score)' from the matcher's fuzzy_candidates column."""
    out = []
    if isinstance(cands, str):
        for part in cands.split("; "):
            m = _CAND_RE.match(part.strip())
            if m:
                out.append((m.group(1), float(m.group(2))))
    return out


def best_guess(brand: str, generic, fuzzy_candidates: str, imd_exact_name: str, imd_composition: str,
               az: KaggleIndex) -> dict:
    """Return {best_guess, guess_composition, guess_source, reason} for one brand (rules in module doc)."""
    gt_ings = parse_gt_generic(generic)
    has_generic = bool(gt_ings)

    # 1. exact name in mohneesh7
    if imd_exact_name:
        agree = composition_agreement(gt_ings, imd_composition.split(" + ")) if has_generic else "n/a"
        if agree in ("full", "partial", "n/a"):
            why = "same drug as published" if has_generic else "published generic not given"
            return {"best_guess": imd_exact_name, "guess_composition": imd_composition,
                    "guess_source": "mohneesh7",
                    "reason": f"exact name in the mohneesh7 table (not in A-Z); {why}"}

    options = []
    for key, score in _candidates(fuzzy_candidates):
        if key in az.by_nonum:
            options.append((key, score, _best_group(az.rows_for(az.by_nonum[key]), gt_ings)))
    # 2. similar name with the same drug
    agreeing = [o for o in options
                if _AGREE_RANK[o[2]["composition_agreement"]] >= 2 and o[1] >= GUESS_MIN_SCORE]
    if agreeing:
        key, score, info = max(agreeing, key=lambda o: (_AGREE_RANK[o[2]["composition_agreement"]], o[1]))
        caution = ("" if key[:1] == key_nonum(brand)[:1]
                   else "; CAUTION: different first letter, may be another brand with the same drug")
        return {"best_guess": info["kaggle_name"], "guess_composition": info["kaggle_composition"],
                "guess_source": "A-Z",
                "reason": f"similar A-Z name (score {score:.0f}) with the same drug as published{caution}"}
    # 3. no published generic: same stem or very close spelling
    if not has_generic and options:
        stem, kn = parse_name(brand)["stem"], key_nonum(brand)
        for key, score, info in sorted(options, key=lambda o: -o[1]):
            if parse_name(info["kaggle_name"])["stem"] == stem:
                return {"best_guess": info["kaggle_name"], "guess_composition": info["kaggle_composition"],
                        "guess_source": "A-Z",
                        "reason": f"same brand stem '{stem}' in A-Z, but this exact variant is not listed; "
                                  "published generic not given, so the drug could not be checked"}
            if score >= GUESS_CLOSE_SCORE and key[:1] == kn[:1]:
                return {"best_guess": info["kaggle_name"], "guess_composition": info["kaggle_composition"],
                        "guess_source": "A-Z",
                        "reason": f"very similar A-Z name (score {score:.0f}), probably a spelling variant; "
                                  "published generic not given, so the drug could not be checked"}
    # 4. not found
    if options:
        key, score, info = max(options, key=lambda o: o[1])
        reason = (f"closest A-Z name '{info['kaggle_name']}' (score {score:.0f}) contains "
                  f"{info['kaggle_composition'] or 'an unknown drug'}"
                  + (", not the published drug" if has_generic else "; no published generic to confirm it"))
    else:
        reason = "no similar name in A-Z"
    return {"best_guess": NOT_FOUND, "guess_composition": "", "guess_source": "", "reason": reason}


def build_quick_confirm(test: pd.DataFrame, az: KaggleIndex) -> pd.DataFrame:
    """One row per needs_review brand in the test set, plus pending-correction rows."""
    recs = []
    for r in test.to_dict("records"):
        for s, other in (("a", "b"), ("b", "a")):
            base = {"pair_id": r["pair_id"], "side": s, "brand": r[f"brand_{s}"],
                    "published_generic": r[f"generic_{s}"], "partner_brand": r[f"brand_{other}"]}
            if r[f"in_kaggle_{s}"] in ("needs_review", "not_found"):
                imd_comp = r.get(f"imd_composition_{s}")
                imd_comp = imd_comp if isinstance(imd_comp, str) else ""
                imd_name = r[f"brand_{s}"] if r.get(f"in_imd_{s}") == "exact" else ""
                g = best_guess(r[f"brand_{s}"], r[f"generic_{s}"], r[f"fuzzy_candidates_{s}"],
                               imd_name, imd_comp, az)
                recs.append({"confirm_id": f"{r['pair_id']}-{s}", "kind": "match", **base, **g})
            corr = PENDING_CORRECTIONS.get((r["pair_id"], s))
            if corr:
                recs.append({"confirm_id": f"{r['pair_id']}-{s}-correction", "kind": "correction", **base,
                             "best_guess": f"composition is {corr[0]}", "guess_composition": corr[0],
                             "guess_source": "A-Z", "reason": corr[1]})
    df = pd.DataFrame(recs).fillna("")
    df["confirm"] = ""
    df["notes"] = ""
    return df[SHEET_COLS]


def write_quick_confirm(df: pd.DataFrame, path: Path) -> None:
    """Write the sheet with a Yes/No dropdown in the 'confirm' column."""
    wb = Workbook()
    ws = wb.active
    ws.title = "confirm"
    ws.append(SHEET_COLS)
    for rec in df[SHEET_COLS].itertuples(index=False):
        ws.append(list(rec))
    widths = {"reason": 70, "best_guess": 30, "guess_composition": 35, "published_generic": 28}
    yellow = PatternFill("solid", fgColor="FFF2CC")
    for j, c in enumerate(SHEET_COLS, start=1):
        cell = ws.cell(row=1, column=j)
        cell.font = Font(bold=True)
        ws.column_dimensions[cell.column_letter].width = widths.get(c, 14)
        for i in range(1, len(df) + 2):
            ws.cell(row=i, column=j).alignment = Alignment(wrap_text=True, vertical="top")
            if c in ("confirm", "notes"):
                ws.cell(row=i, column=j).fill = yellow
    letter = ws.cell(row=1, column=SHEET_COLS.index("confirm") + 1).column_letter
    dv = DataValidation(type="list", formula1='"Yes,No"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"{letter}2:{letter}{max(len(df) + 1, 2)}")
    ws.freeze_panes = "F2"
    info = wb.create_sheet("instructions")
    for line in [
        "DawaSafe: quick confirmation of ground-truth brands",
        "",
        "For each row, 'best_guess' is our single best guess for this brand in the Kaggle data",
        "(or 'not found'), with the reason. Tick confirm = Yes if the guess is right, No if not.",
        "Yes on a product name: that product is the brand. No: the brand is treated as not found.",
        "Rows marked 'not found' are treated as not found either way.",
        "Correction rows: Yes = use the corrected composition; No = keep the published one.",
        "Leave confirm blank if unsure; the brand then stays unconfirmed.",
        "Do not edit other columns or delete rows.",
    ]:
        info.append([line])
    info.column_dimensions["A"].width = 100
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def has_ticks(path: Path) -> bool:
    """True if any row of an existing sheet has been ticked."""
    df = pd.read_excel(path, sheet_name="confirm", dtype=str).fillna("")
    return bool((df["confirm"].str.strip() != "").any())


def read_quick_confirm(path: Path) -> pd.DataFrame:
    """Read a ticked sheet and convert it to the decision format used by test_sets.apply_review.

    Returns one row per ticked row (columns DECISION_COLS); decision_match is
    'suggested_correct' | 'not_found' | '' and decision_composition_source is
    'kaggle' | 'published' | ''.
    """
    df = pd.read_excel(path, sheet_name="confirm", dtype=str).fillna("")
    df["confirm"] = df["confirm"].str.strip().str.capitalize()
    bad = df[~df["confirm"].isin(["", "Yes", "No"])]
    if len(bad):
        raise ReviewError("confirm must be Yes, No or blank: " + ", ".join(bad["confirm_id"]))
    if df["confirm_id"].duplicated().any():
        raise ReviewError("duplicate confirm_id rows")
    recs = []
    for r in df[df["confirm"] != ""].to_dict("records"):
        rec = dict.fromkeys(DECISION_COLS, "")
        rec.update(pair_id=r["pair_id"], side=r["side"], reviewer="quick_confirm",
                   confirm_id=r["confirm_id"], confirm=r["confirm"])
        if r["kind"] == "correction":
            rec["decision_composition_source"] = "kaggle" if r["confirm"] == "Yes" else "published"
        elif r["confirm"] == "Yes" and r["best_guess"] != NOT_FOUND:
            rec.update(decision_match="suggested_correct", resolved_kaggle_name=r["best_guess"],
                       resolved_kaggle_composition=r["guess_composition"], resolved_source=r["guess_source"])
        else:
            rec["decision_match"] = "not_found"
        recs.append(rec)
    return pd.DataFrame(recs, columns=DECISION_COLS)
