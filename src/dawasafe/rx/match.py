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
              "nasal": "nasal spray", "spray": "nasal spray", "dry": "dry syrup"}
SKIP = {"patient", "signature", "medicine", "dose", "duration", "item", "qty", "mrp", "amount", "total", "date",
        "reg", "rx", "opd", "prescription", "tax", "invoice"}
_STRENGTH = re.compile(r"\d+(\.\d+)?\s*(mg|mcg|g|ml|iu|%|units?)\b", re.I)
_LEAD_NUM = re.compile(r"^\s*\(?\d{1,2}[.)]?\s+")
# where the name part of a medicine line ends: dosing, duration, instructions, prices
_TAIL = re.compile(r"(\s\S{1,3}\s*-\s*\S{1,3}\s*-\s*\S{1,3}(\s|$)|\bSOS\b|\bx\s*\d+\s*(day|week|month)s?\b"
                   r"|\bcontinue\b|\(x\d\)|\b(after|before) food\b|\bat bedtime\b|\s\d+\.\d{2}\b)", re.I)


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
        s = _LEAD_NUM.sub("", text.strip())
        toks = s.split()
        if not toks or re.sub(r"[^a-z]", "", toks[0].lower()) in SKIP:
            return None
        form = _form_word(toks[0])
        if form:
            rest = " ".join(toks[1:])
            if form in ("eye drop", "ear drop", "nasal spray", "dry syrup") and len(toks) > 1:
                rest = " ".join(toks[2:]) if _form_word(toks[1]) else rest
            return (rest, form) if rest else None
        if _STRENGTH.search(s):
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
