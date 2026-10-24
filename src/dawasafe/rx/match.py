"""OCR text -> medicine lines -> catalogue brands (Phase 5b).

1. A text segment is a *medicine candidate* if its first word is (close to) a
   dosage-form abbreviation (Tab., Cap., Syp., Inj., ...) or it contains a
   strength (a number with a unit). Header and column words are skipped.
2. The leading list number and form word are removed, and the line is cut at
   the first dosing/duration/price column (OCR engines often read a table row
   as one line: "Tab. Fmx CV 500mg/125mg 1-1-1 x 10 days"); the rest is parsed
   with the brand parser into stem, variant, strength.
3. The stem is looked up in the catalogue: exact match first, then the closest
   stem by rapidfuzz ratio (>= MATCH_MIN, same first letter). OCR errors such as
   'Olvanee' -> 'olvance' are fixed here; the match score is kept so that
   low-confidence matches can be shown as such. Before the fuzzy step, a stem
   written together with its suffix ("PanD") is split when the matcher knows the
   brand's suffixes (``unit_variants``) and the end of the word is one of them.

Version 2 rules (2026-10-24, after the error analysis of the 39 real printed prescriptions;
general patterns only, see ``clean_line`` and ``BrandMatcher.candidate``):
- a list number glued to the line ("6)VELTAM", "5NICARDIA", ")TAB") is removed;
- a form word joined to the name by a dot, comma or colon ("TAB.ISMET", "INJ.LANTUS") is split off;
- "T" / "C" before a name are read as tablet / capsule ("T Ecosprin 75mg");
- letters OCR confuses with digits are mapped back in strengths ("2OMG" -> "20MG", "BOMG" -> "80MG",
  "S0/500" -> "50/500"): only in a token that ends in a unit (with a real digit, or all capitals),
  or that starts with a digit or is a ratio with a digit, so names such as "B12" or "Lobg" are untouched;
- a line is also a medicine line when a form word follows the name ("KETOHALTS DS TAB") or when the
  name ends in a bare number or ratio of at most 4 digits ("PANTOCID 40", "TELMA AM 40 + 5"; not IDs);
- text in brackets after the name (usually the composition) is cut ("FOLVITE (FOLIC ACID 5 MG)");
- more header/column words are skipped (Composition, Timing, Notes, ...).
Version 1 (the pre-declared rules) is the main real-prescription result; version 2 on the same 39
prescriptions is reported only as "after error analysis (optimistic)".

Returns one MatchedMedicine per accepted line. Matching only identifies what is
printed; LASA alerts are added in dawasafe.rx.alerts.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

from dawasafe.data.brand_parser import parse_name

MATCH_MIN = 85
FORM_WORDS = {"tab": "tablet", "tabs": "tablet", "tablet": "tablet", "cap": "capsule", "caps": "capsule",
              "capsule": "capsule", "syp": "syrup", "syrup": "syrup", "inj": "injection", "injection": "injection",
              "susp": "suspension", "oint": "ointment", "drops": "drop", "drop": "drop", "cream": "cream",
              "gel": "gel", "lotion": "lotion", "soln": "solution", "eye": "eye drop", "ear": "ear drop",
              "nasal": "nasal spray", "spray": "nasal spray", "dry": "dry syrup", "tablets": "tablet",
              "capsules": "capsule", "powder": "powder", "pow": "powder", "sachet": "sachet"}
SHORT_FORMS = {"t": "tablet", "c": "capsule"}      # "T. Pan 40", "C. Pantop": first word only
SKIP = {"patient", "signature", "medicine", "dose", "duration", "item", "qty", "mrp", "amount", "total", "date",
        "reg", "rx", "opd", "prescription", "tax", "invoice", "composition", "timing", "notes", "note", "advice",
        "diagnosis", "remarks", "instructions", "instruction", "schedule", "route", "frequency", "dosage", "daily",
        "morning", "night", "investigations", "continue", "name", "sno", "sr", "no", "drug", "medicines",
        "medication", "days", "months", "weeks"}
_STRENGTH = re.compile(r"\d+(\.\d+)?\s*(mg|mcg|g|ml|iu|%|units?)\b", re.I)
_LEAD_NUM = re.compile(r"^\s*\(?\d{1,2}[.)]?\s+")
_LEAD_GLUED = re.compile(r"^\s*(?:[(\[]?\d{1,2}\s*[.)\]]|[)\]]|\d{1,2}(?=[A-Z][A-Za-z]{2}))\s*")
_JOINED_FORM = re.compile(r"^([A-Za-z]{1,7})[.,:](?=[A-Za-z])")
_DIGITLIKE = str.maketrans("OoIlSB", "001158")
_UNIT_TOKEN = re.compile(r"^([0-9OoIlSB.]+)((?i:mg|mcg|ml|g|iu|gm))$")
_RATIO_TOKEN = re.compile(r"^[0-9OoIlSB.]+(?:[/+][0-9OoIlSB.]+)+$")
# a bare strength has at most 4 digits (IDs, phone and bill numbers are longer)
_BARE_NUMBER_END = re.compile(r"[A-Za-z]{3,}[A-Za-z\- ]*?[\s-]\d{1,4}(\.\d+)?(\s*[/+]\s*\d{1,4}(\.\d+)?)*\.?$")
# where the name part of a medicine line ends: dosing, duration, instructions, prices
_TAIL = re.compile(r"(\s\S{1,3}\s*-\s*\S{1,3}\s*-\s*\S{1,3}(\s|$)|\bSOS\b|\bx\s*\d+\s*(day|week|month)s?\b"
                   r"|\bcontinue\b|\(x\d\)|\b(after|before) food\b|\bat bedtime\b|\s\d+\.\d{2}\b)", re.I)


def _fix_digits(tok: str) -> str:
    """'2OMG' -> '20MG', 'BOMG' -> '80MG', 'S0/500' -> '50/500'; other tokens unchanged."""
    m = _UNIT_TOKEN.match(tok)
    if m and (any(c.isdigit() for c in m.group(1)) or (len(m.group(1)) >= 2 and tok.isupper())):
        return m.group(1).translate(_DIGITLIKE) + m.group(2)
    if _RATIO_TOKEN.match(tok) and any(c.isdigit() for c in tok):
        return tok.translate(_DIGITLIKE)
    if tok[:1].isdigit() and _UNIT_TOKEN.match(tok) is None and re.fullmatch(r"[0-9OoIlSB.]+", tok):
        return tok.translate(_DIGITLIKE)
    return tok


def clean_line(text: str) -> str:
    """General OCR clean-up of one line before the medicine-line rules (version 2, see module docstring)."""
    s = _LEAD_GLUED.sub("", text.strip())
    m = _JOINED_FORM.match(s)
    if m and (m.group(1).lower() in FORM_WORDS or m.group(1).lower() in SHORT_FORMS):
        s = m.group(1) + " " + s[m.end():]
    return " ".join(_fix_digits(t) for t in s.split())


def name_part(text: str) -> str:
    """The text before the first dosing/duration/price column."""
    m = _TAIL.search(text)
    return text[:m.start()].strip() if m else text.strip()


@dataclass
class MatchedMedicine:
    """A medicine line read from the prescription and its catalogue match."""
    text: str                  # OCR text of the line
    query_stem: str            # stem parsed from the OCR text
    stem: str                  # matched catalogue stem ('' if none)
    variant: str
    strength: str
    form: str
    score: float               # 100 = exact stem match
    box: list | None = None


def _form_word(tok: str) -> str:
    t = re.sub(r"[^a-z]", "", tok.lower())
    if not t:
        return ""
    if t in FORM_WORDS:
        return FORM_WORDS[t]
    best = process.extractOne(t, list(FORM_WORDS), scorer=fuzz.ratio, score_cutoff=75) if len(t) >= 3 else None
    return FORM_WORDS[best[0]] if best else ""


class BrandMatcher:
    """Stem index over the catalogue (stems.parquet order)."""

    def __init__(self, stems: list[str], unit_variants: dict[str, set[str]] | None = None):
        """``unit_variants``: stem -> first suffix words of its catalogue units ({'pan': {'d', 'l', ...}}),
        used to split "PanD" into Pan + D; without it, only exact and fuzzy stem matching are used."""
        self.stems = list(map(str, stems))
        self.unit_variants = unit_variants or {}
        self.index = {s: i for i, s in enumerate(self.stems)}
        self.by_first = pd.Series(np.arange(len(self.stems))).groupby([s[:1] for s in self.stems]).apply(list).to_dict()

    def candidate(self, text: str) -> tuple[str, str] | None:
        """(remaining name text, form) if the segment looks like a medicine line, else None."""
        s = _LEAD_NUM.sub("", clean_line(text))
        toks = s.split()
        if not toks or re.sub(r"[^a-z]", "", toks[0].lower()) in SKIP:
            return None
        first = re.sub(r"[^a-z]", "", toks[0].lower())
        form = SHORT_FORMS.get(first, "") if len(toks) > 1 and toks[0].rstrip(".").isalpha() else ""
        form = form or _form_word(toks[0])
        if form:
            rest = " ".join(toks[1:])
            if form in ("eye drop", "ear drop", "nasal spray", "dry syrup") and len(toks) > 1:
                rest = " ".join(toks[2:]) if _form_word(toks[1]) else rest
            return (rest, form) if rest else None
        if _STRENGTH.search(s):
            return s, ""
        later = [FORM_WORDS[w] for w in (re.sub(r"[^a-z]", "", t.lower()) for t in toks[1:]) if w in FORM_WORDS]
        if later:                                     # form word after the name: "KETOHALTS DS TAB"
            return s, later[0]
        if _BARE_NUMBER_END.fullmatch(name_part(s)):  # bare number or ratio: "PANTOCID 40"
            return s, ""
        return None

    def split_suffix(self, stem: str) -> tuple[str, str] | None:
        """('pan', 'd') for 'pand' if 'pan' is a stem with a unit whose suffix starts with 'd'."""
        for k in range(len(stem) - 1, 1, -1):
            head, tail = stem[:k], stem[k:]
            if head in self.index and tail in self.unit_variants.get(head, ()):
                return head, tail
        return None

    def match_stem(self, stem: str) -> tuple[str, float]:
        if not stem:
            return "", 0.0
        if stem in self.index:
            return stem, 100.0
        pool = self.by_first.get(stem[:1], [])
        if not pool:
            return "", 0.0
        best = process.extractOne(stem, [self.stems[i] for i in pool], scorer=fuzz.ratio, score_cutoff=MATCH_MIN)
        return (best[0], float(best[1])) if best else ("", 0.0)

    def match_segments(self, segments: list[dict]) -> list[MatchedMedicine]:
        """``segments``: [{'text': ..., 'box': ...}] from an OCR engine."""
        out = []
        for seg in segments:
            c = self.candidate(seg["text"])
            if c is None:
                continue
            rest, form = c
            rest = re.sub(r"\s*\(.*$", "", rest) if re.match(r"\s*[A-Za-z]", rest) else rest   # bracketed composition
            p = parse_name(name_part(rest))
            if p["stem"] not in self.index and not p["variant"] and (sp := self.split_suffix(p["stem"])):
                p["stem"], p["variant"] = sp
            stem, score = self.match_stem(p["stem"])
            if not stem:
                continue
            out.append(MatchedMedicine(text=seg["text"], query_stem=p["stem"], stem=stem, variant=p["variant"],
                                       strength=p["strength"], form=form or p["form"], score=score,
                                       box=seg.get("box")))
        return out
