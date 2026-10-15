"""Parse the ISMP List of Confused Drug Names PDF into a clean pair table.

PDF layout (checked on the June 2024 edition): each page has two side-by-side
two-column tables, "Drug Name" | "Confused Drug Name". Each confusable pair
is listed twice (A -> B and B -> A). Brand names are printed in dark grey and
generic names in red, and tall-man letters are set in bold capitals
(e.g. "acetaZOLAMIDE"). An asterisk marks newly added pairs. Cells can wrap
over several lines and can carry notes in round or square brackets, e.g.
"Afrin (saline)" or "Capadex [non-US product]".

Output columns of :func:`parse_confused_pdf`:
    name_a, name_b       cleaned names: lowercase, no notes, no asterisk
    note_a, note_b       bracketed notes stripped from the names ('' if none)
    raw_a, raw_b         cell text as printed (wrapped lines joined)
    type_a, type_b       'brand' | 'generic' | 'unknown', from the text colour
    is_new               True if either side carries the '*' (newly added) mark
    symmetric            True if the reverse direction B -> A is also listed
    same_name_after_clean True if name_a == name_b once notes are removed
                         (e.g. "Afrin (saline)" vs "Afrin (oxymetazoline)")
    page                 1-based PDF page of the first occurrence
    source               edition label
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pymupdf

SOURCE_LABEL = "ISMP List of Confused Drug Names (updated through June 2024)"

# Text colours used in the PDF (sRGB ints as returned by PyMuPDF)
BRAND_COLOR = 0x1D252C   # dark grey: brand names
GENERIC_COLOR = 0xF32836  # red: generic names / other products

HEADER_CELLS = {"drug name", "confused drug name"}

# Typos in the published PDF, corrected after cleaning. Each is logged in
# results/data_issues.md. Key: cleaned name as printed -> corrected name.
KNOWN_TYPOS = {
    "pyridostigminee": "pyridostigmine",  # page 9; printed correctly on page 10
}

_BRACKET_RE = re.compile(r"\s*[\(\[]([^\)\]]*)[\)\]]")


def join_cell_text(text: str | None) -> str:
    """Join a wrapped table cell into one line and collapse whitespace.

    A line that ends in a hyphen (e.g. "providone-" + "iodine") is joined
    without a space so the hyphenated word stays intact.
    """
    if not text:
        return ""
    parts = [p.strip() for p in text.splitlines() if p.strip()]
    out = ""
    for p in parts:
        if out.endswith("-"):
            out += p
        elif out:
            out += " " + p
        else:
            out = p
    return re.sub(r"\s+", " ", out).strip()


def clean_name(raw: str) -> tuple[str, str, bool]:
    """Turn a printed ISMP name into (clean_name, note, is_new).

    - '*' (newly added marker) is removed and reported as ``is_new``.
    - Text in (...) or [...] is moved to ``note`` (several notes joined by '; ').
    - Tall-man letters are lowercased: 'acetaZOLAMIDE' -> 'acetazolamide'.
    - Whitespace is collapsed; trailing punctuation is stripped.

    >>> clean_name("Allegra (fexofenadine)")
    ('allegra', 'fexofenadine', False)
    >>> clean_name("Cabenuva*")
    ('cabenuva', '', True)
    """
    s = join_cell_text(raw)
    is_new = "*" in s
    s = s.replace("*", "")
    notes = [n.strip() for n in _BRACKET_RE.findall(s) if n.strip()]
    s = _BRACKET_RE.sub("", s)
    s = re.sub(r"\s+", " ", s).strip(" ,;").lower()
    note = "; ".join(notes).lower()
    note = re.sub(r"\s+", " ", note)
    s = KNOWN_TYPOS.get(s, s)
    return s, note, is_new


def _cell_type(page: pymupdf.Page, bbox) -> str:
    """Classify a cell as brand/generic from the colour of its first text span.

    The first span is the drug name itself; bracketed notes after it may be in
    another colour (e.g. "Afrin" in black followed by "(saline)" in red).
    """
    for block in page.get_text("dict", clip=pymupdf.Rect(bbox))["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                if span["text"].strip() and span["text"].strip() != "*":
                    return {BRAND_COLOR: "brand", GENERIC_COLOR: "generic"}.get(span["color"], "unknown")
    return "unknown"


def extract_directed_rows(pdf_path: Path) -> pd.DataFrame:
    """Extract every (Drug Name -> Confused Drug Name) row from the PDF, as printed."""
    rows = []
    with pymupdf.open(pdf_path) as doc:
        for pno, page in enumerate(doc, start=1):
            for table in page.find_tables().tables:
                if table.col_count != 2:
                    raise ValueError(f"page {pno}: expected 2 columns, got {table.col_count}")
                texts = table.extract()
                for trow, text in zip(table.rows, texts):
                    a, b = join_cell_text(text[0]), join_cell_text(text[1])
                    if a.lower() in HEADER_CELLS and b.lower() in HEADER_CELLS:
                        continue
                    if not a or not b:
                        raise ValueError(f"page {pno}: empty cell in row {text!r}")
                    rows.append({"raw_a": a, "raw_b": b,
                                 "type_a": _cell_type(page, trow.cells[0]),
                                 "type_b": _cell_type(page, trow.cells[1]),
                                 "page": pno})
    return pd.DataFrame(rows)


def to_symmetric_pairs(directed: pd.DataFrame) -> pd.DataFrame:
    """Collapse A->B and B->A into one undirected pair.

    The pair key is the sorted pair of full cleaned names *including* their
    notes, so "Afrin (saline)" vs "Afrin (oxymetazoline)" stays one pair
    rather than collapsing into "afrin" vs "afrin".
    """
    recs = []
    for r in directed.itertuples(index=False):
        na, nota, new_a = clean_name(r.raw_a)
        nb, notb, new_b = clean_name(r.raw_b)
        full_a = f"{na} ({nota})" if nota else na
        full_b = f"{nb} ({notb})" if notb else nb
        recs.append({"full_a": full_a, "full_b": full_b,
                     "name_a": na, "name_b": nb, "note_a": nota, "note_b": notb,
                     "raw_a": r.raw_a.replace("*", "").strip(), "raw_b": r.raw_b.replace("*", "").strip(),
                     "type_a": r.type_a, "type_b": r.type_b,
                     "is_new": new_a or new_b, "page": r.page})
    df = pd.DataFrame(recs)
    df["key"] = [tuple(sorted(k)) for k in zip(df.full_a, df.full_b)]
    directed_keys = set(zip(df.full_a, df.full_b))
    df["symmetric"] = [(b, a) in directed_keys for a, b in zip(df.full_a, df.full_b)]

    # keep the first occurrence of each undirected pair, oriented so name_a <= name_b
    df = df.drop_duplicates("key", keep="first").copy()
    swap = df.full_a > df.full_b
    for left, right in (("name_a", "name_b"), ("note_a", "note_b"), ("raw_a", "raw_b"),
                        ("type_a", "type_b"), ("full_a", "full_b")):
        df.loc[swap, [left, right]] = df.loc[swap, [right, left]].to_numpy()
    df["same_name_after_clean"] = df.name_a == df.name_b
    df["source"] = SOURCE_LABEL
    cols = ["name_a", "name_b", "note_a", "note_b", "raw_a", "raw_b", "type_a", "type_b",
            "is_new", "symmetric", "same_name_after_clean", "page", "source"]
    return df.sort_values(["name_a", "name_b"]).reset_index(drop=True)[cols]


def parse_confused_pdf(pdf_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (directed_rows, undirected_pairs) for the ISMP confused-names PDF."""
    directed = extract_directed_rows(pdf_path)
    return directed, to_symmetric_pairs(directed)
