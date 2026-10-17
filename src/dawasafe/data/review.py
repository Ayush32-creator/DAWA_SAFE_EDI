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

Team notes on "No" rows (team decision 2026-10-17)
-------------------------------------------------
When the team ticked No, the ``notes`` column often names the real product
("Exists: Acein 10mg (enalapril), PharmEasy"). :func:`parse_note_product`
reads the product name and composition from such a note, and
:func:`resolve_note_product` looks the product up in A-Z and mohneesh7:
- found in Kaggle  -> reviewed_match with that Kaggle product and composition
- not in Kaggle    -> outside_kaggle, with the composition from the note
Notes that do not say the product exists ("Different brand; only the drug
matches") leave the row as not found. Every parsed note is written to an
audit table so the team can check the reading.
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
from dawasafe.data.normalize import key_alnum, key_nonum, parse_gt_generic
from dawasafe.data.test_sets import PENDING_CORRECTIONS

GUESS_MIN_SCORE = 75     # fuzzy score needed when the drug also agrees
GUESS_CLOSE_SCORE = 88   # fuzzy score needed when the drug cannot be checked
NOT_FOUND = "not found"
_CAND_RE = re.compile(r"^(.*) \((\d+)\)$")
SHEET_COLS = ["confirm_id", "kind", "pair_id", "side", "brand", "published_generic", "partner_brand",
              "best_guess", "guess_composition", "guess_source", "reason", "confirm", "notes"]
DECISION_COLS = ["pair_id", "side", "decision_match", "resolved_kaggle_name", "resolved_kaggle_composition",
                 "resolved_source", "decision_composition_source", "decision_composition_text",
                 "reviewer", "confirm_id", "confirm", "note_product", "note_composition", "note_lookup"]

# Notes the regexes cannot read cleanly: confirm_id -> (product name, composition).
# An empty composition means the note confirms the product but does not state its drug.
NOTE_OVERRIDES = {
    "P16-b": ("Diovol", ""),                        # "Diovol antacid range (tablets, suspensions)"
    "P20-a": ("Digene Antacid Antigas Gel", ""),    # "(Abbott)" is the company
    "P35-a": ("Nipcare Modified Lanolin Cream", "lanolin"),
    "H02-a": ("Alnacob OD Softgel", ""),            # "(truemeds.in, 1mg)" are sources; "composition not checked"
}
_QUOTE = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})
_NOTE_PATTERNS = [
    re.compile(r"Match\s*=\s*(?P<name>[^(\"]+?)\s*\((?P<comp>[^)]*)\)"),
    re.compile(r"(?:Exists|Real brand is)(?: exactly)?(?: as)?\s*:?\s*'(?P<name>[^']+)'[^(.]*(?:\((?P<comp>[^)]*)\))?", re.I),
    re.compile(r"Exists(?: exactly)?\s*:\s*(?P<name>[^(.]+?)\s*(?:\((?P<comp>[^)]*)\)|\.|$)", re.I),
]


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


def clean_note_composition(comp: str) -> str:
    """Turn a note's bracketed composition into 'a + b + c'.

    Drops a leading label ('amino acids: ...', 'Ayurvedic: ...'), trailing
    company/category text after a comma in a '+' list ('cefadroxil +
    probenecid, DWD'), and '...'. A comma list without '+' is read as
    ingredients.
    """
    comp = (comp or "").replace("...", "").strip()
    if ":" in comp:
        comp = comp.split(":", 1)[1]
    if "+" in comp:
        comp = comp.split(",")[0]
    else:
        comp = " + ".join(p.strip() for p in comp.split(",") if p.strip())
    return " + ".join(p.strip() for p in comp.split("+") if p.strip())


def parse_note_product(note: str, confirm_id: str = "") -> tuple[str, str] | None:
    """(product name, composition) named by a team note, or None if the note names no product.

    Only notes that say the product exists are read ('Exists: ...', "Exists as
    '...'", "Real brand is '...'", 'Match = ...'); notes on the
    :data:`NOTE_OVERRIDES` list are taken from there.
    """
    if confirm_id in NOTE_OVERRIDES:
        return NOTE_OVERRIDES[confirm_id]
    text = (note or "").translate(_QUOTE).replace('"', "")
    for pat in _NOTE_PATTERNS:
        m = pat.search(text)
        if m:
            return m.group("name").strip(" '"), clean_note_composition(m.group("comp") or "")
    return None


def _stem_rows(name: str, az: KaggleIndex) -> pd.DataFrame:
    """A-Z products with the same brand stem and variant as ``name``.

    A name without a variant ('Diovol', a product range) accepts any variant;
    'Val Fcd' does not accept 'Val XR', and 'Alnacob OD' does not accept
    'Alnacob Forte'.
    """
    parsed = parse_name(name)
    stem, variant = parsed["stem"], parsed["variant"]
    key = stem.replace(" ", "").replace("-", "")
    if not key:
        return az.products.iloc[[]]
    idx = [i for k, ii in az.by_nonum.items() if k.startswith(key) for i in ii]
    rows = az.rows_for(idx)
    keep = [(q := parse_name(n))["stem"] == stem and (not variant or q["variant"] == variant)
            for n in rows["name"]]
    return rows[keep]


def resolve_note_product(name: str, composition: str, published_generic, az: KaggleIndex,
                         imd: KaggleIndex) -> dict:
    """Look up a product named in a team note.

    Order: exact name in A-Z, same brand stem in A-Z, exact name in mohneesh7.
    A Kaggle hit is only used when its drug agrees with the note's composition
    (or the note gives none). Returns decision fields for :data:`DECISION_COLS`.
    """
    ings = parse_gt_generic(composition) or parse_gt_generic(published_generic)
    found = []
    for label, index, how in (("A-Z", az, "exact name"), ("A-Z", az, "same brand stem"),
                              ("mohneesh7", imd, "exact name")):
        if how == "same brand stem":
            rows = _stem_rows(name, az)
        else:
            hit = next((t[k] for k, t in ((key_alnum(name), index.by_alnum), (key_nonum(name), index.by_nonum))
                        if k and k in t), None)
            rows = index.rows_for(hit) if hit is not None else index.products.iloc[[]]
        if len(rows):
            info = _best_group(rows, ings)
            found.append(f"{label} {how}: {info['kaggle_name']} ({info['kaggle_composition']})")
            if not ings or info["composition_agreement"] != "none":
                return {"decision_match": "suggested_correct", "resolved_kaggle_name": info["kaggle_name"],
                        "resolved_kaggle_composition": info["kaggle_composition"], "resolved_source": label,
                        "note_lookup": f"found: {label} {how}"}
    if composition:
        comp, why = composition, "composition from the note"
    elif parse_gt_generic(published_generic):
        comp, why = " + ".join(parse_gt_generic(published_generic)), \
            "note gives no composition; published generic used"
    else:
        comp, why = "", "no composition known"
    rejected = ("; Kaggle name hit with a different drug: " + "; ".join(found)) if found else ""
    return {"decision_match": "outside_kaggle", "resolved_kaggle_name": name,
            "resolved_kaggle_composition": comp, "resolved_source": "team_note",
            "note_lookup": f"not in A-Z or mohneesh7 ({why}){rejected}"}


def has_ticks(path: Path) -> bool:
    """True if any row of an existing sheet has been ticked."""
    df = pd.read_excel(path, sheet_name="confirm", dtype=str).fillna("")
    return bool((df["confirm"].str.strip() != "").any())


def read_quick_confirm(path: Path, az: KaggleIndex | None = None, imd: KaggleIndex | None = None) -> pd.DataFrame:
    """Read a ticked sheet and convert it to the decision format used by test_sets.apply_review.

    Returns one row per ticked row (columns DECISION_COLS); decision_match is
    'suggested_correct' | 'outside_kaggle' | 'not_found' | '' and
    decision_composition_source is 'kaggle' | 'published' | ''. With ``az``
    and ``imd`` given, No rows whose note names the real product are resolved
    through :func:`resolve_note_product`; without them they stay not found.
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
        elif r["confirm"] == "No" and az is not None and (p := parse_note_product(r["notes"], r["confirm_id"])):
            rec.update(note_product=p[0], note_composition=p[1], reviewer="quick_confirm (team note)",
                       **resolve_note_product(p[0], p[1], r["published_generic"], az, imd))
        else:
            rec["decision_match"] = "not_found"
        recs.append(rec)
    return pd.DataFrame(recs, columns=DECISION_COLS)
