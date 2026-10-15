"""Parse ISMP High-Alert Medications PDF(s) into a flat table.

The acute-care list (2024 edition) is a single page with two text sections:
"Classes/Categories of Medications" and "Specific Medications". Items are one
per line; long items wrap onto the next line, and the antithrombotic class
has indented sub-items starting with an em dash ("—").

Output columns:
    item       the class or drug name, lowercased (tall-man letters removed),
               without the "(e.g., ...)" list
    type       'class' or 'drug'
    setting    'acute' or 'community'
    examples   example drugs from "(e.g., ...)", lowercased, '; '-separated
    qualifier  text after the first comma of the item (route/form/strength,
               e.g. 'IV', 'oral, nononcologic use')
    parent     for sub-items, the parent class (e.g. 'antithrombotic agents')
    raw        the item text as printed (wrapped lines joined)
    source     edition label
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pymupdf

_EG_RE = re.compile(r"\(e\.g\.,\s*([^\)]*)\)")

# Words that describe a route of administration rather than a drug
ROUTE_WORDS = {"oral", "sublingual", "parenteral", "transdermal", "iv", "im", "subcutaneous",
               "intrathecal", "epidural", "inhaled", "topical", "rectal"}


def _logical_lines(lines: list[str]) -> list[str]:
    """Join wrapped physical lines into logical items using bracket balance.

    A line is a continuation if the previous logical line still has an
    unclosed '('. Lines that are only a tab or whitespace are dropped.
    """
    out: list[str] = []
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        if out and out[-1].count("(") > out[-1].count(")"):
            out[-1] = f"{out[-1]} {ln}"
        else:
            out.append(ln)
    return out


def parse_item(raw: str) -> dict:
    """Split one printed item into item / examples / qualifier.

    >>> parse_item("adrenergic antagonists, IV (e.g., propranolol, metoprolol, labetalol)")["item"]
    'adrenergic antagonists'
    """
    drug_examples, route_examples = [], []
    for grp in _EG_RE.findall(raw):
        parts = [e.strip() for e in grp.split(",") if e.strip()]
        # "opioids, all routes of administration (e.g., oral, sublingual, ...)" lists routes, not drugs
        (route_examples if all(p.lower() in ROUTE_WORDS for p in parts) else drug_examples).extend(parts)
    examples = "; ".join(drug_examples)
    text = _EG_RE.sub("", raw)
    text = re.sub(r"\s+", " ", text).replace(" ,", ",").strip(" ,")
    text = re.sub(r"\s*\(special emphasis\*\)", "", text)  # footnote marker on insulin U-500
    text = re.sub(r",?\s*including:$", "", text)
    if "," in text:
        item, qualifier = text.split(",", 1)
    else:
        item, qualifier = text, ""
    if route_examples:
        qualifier = f"{qualifier} ({', '.join(route_examples)})".strip()
    return {"item": item.strip().lower(), "examples": examples.lower(),
            "qualifier": qualifier.strip().lower(), "raw": re.sub(r"\s+", " ", raw).strip()}


def _section(lines: list[str], start: str, stop: str) -> list[str]:
    try:
        i = next(k for k, ln in enumerate(lines) if ln.strip().startswith(start))
        j = next(k for k, ln in enumerate(lines) if k > i and ln.strip().startswith(stop))
    except StopIteration as exc:
        raise ValueError(f"section '{start}' .. '{stop}' not found; PDF layout changed?") from exc
    return lines[i + 1:j]


def parse_high_alert_pdf(pdf_path: Path, setting: str, source: str) -> pd.DataFrame:
    """Parse one ISMP high-alert PDF (acute-care layout)."""
    with pymupdf.open(pdf_path) as doc:
        lines = "\n".join(p.get_text() for p in doc).splitlines()

    rows = []
    parent = ""
    for ln in _logical_lines(_section(lines, "Classes/Categories of Medications", "Abbreviation definitions")):
        is_sub = ln.startswith("—")
        rec = parse_item(ln.lstrip("—").strip())
        if ln.rstrip().endswith("including:"):
            parent = rec["item"]
        rec.update(type="class", parent=parent if is_sub else "")
        rows.append(rec)
    for ln in _logical_lines(_section(lines, "Specific Medications", "Background")):
        rec = parse_item(ln)
        rec.update(type="drug", parent="")
        rows.append(rec)

    df = pd.DataFrame(rows)
    df["setting"] = setting
    df["source"] = source
    return df[["item", "type", "setting", "examples", "qualifier", "parent", "raw", "source"]]
