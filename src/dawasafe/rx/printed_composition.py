"""Compositions printed on a prescription under a brand line (app improvement, 2026-10-25).

Many Indian hospital printouts list the ingredients under each brand, sometimes over several
lines:

    TAB. RENERVE PLUS                         <- medicine line
    ALPHA LIPOIC ACID 200 MG + CHROMIUM       <- composition line (attached to Renerve Plus)
    PICOLINATE 200 MCG + FOLIC ACID 1.5 MG    <- continuation of the same composition
    TAB. STUGERON
    CINNARIZINE (75 MG)                       <- composition line (dose in brackets)

This module only reads such text: it splits it into ingredients, recognises them against the
catalogue's ingredient names, and compares them with the catalogue composition. Which lines are
composition lines is decided in ``dawasafe.rx.match.BrandMatcher.composition_lines``.
"""
from __future__ import annotations

import re

from rapidfuzz import fuzz, process

from dawasafe.data.normalize import base_ingredient, normalize_ingredient

FUZZY_MIN = 90             # OCR misreads of an ingredient name ('METHYLCOBALAMlN'); short names must be exact
# The catalogue mixes vitamin names and chemical names ('vitamin b6' / 'pyridoxine'); both sides of a
# comparison are mapped to one name so that a different spelling is not reported as a different composition.
VITAMIN_ALIASES = {"pyridoxine": "vitamin b6", "cyanocobalamin": "vitamin b12", "thiamine": "vitamin b1",
                   "thiamin": "vitamin b1", "riboflavin": "vitamin b2", "niacinamide": "vitamin b3",
                   "nicotinamide": "vitamin b3", "niacin": "vitamin b3", "ascorbic acid": "vitamin c",
                   "cholecalciferol": "vitamin d3", "folic acid": "vitamin b9", "folate": "vitamin b9",
                   "tocopherol": "vitamin e", "tocopheryl": "vitamin e"}
# a dose is a number that does not follow a letter ('B12', 'D3' are names, not doses)
_DOSE = re.compile(r"(?<![A-Za-z0-9.])\d+(\.\d+)?\s*(mg|mcg|µg|g|gm|ml|iu|%|units?|lac|lakh)?\b", re.I)
_PHARMACOPOEIA = re.compile(r"\b(ip|bp|usp|ph\.? ?eur|eq\.?|equivalent to|each tablet contains|contains)\b", re.I)
_SPLIT = re.compile(r"\s*(?:\+|,|&|;|·|•|\band\b)\s*", re.I)
_DIGIT_IN_WORD = re.compile(r"(?<=[A-Za-z])[015](?=[A-Za-z])")     # OCR digit inside a name: 'C1NNARIZINE'


def clean_chunk(text: str) -> str:
    """'ALPHA LIPOIC ACID 200 MG' -> 'alpha lipoic acid'; '(75 MG)' -> ''; 'Folic Acid IP 1.5mg' -> 'folic acid';
    'VITAMIN B12 500 MCG' -> 'vitamin b12'; 'C1NNARIZINE' -> 'cinnarizine'."""
    s = _DIGIT_IN_WORD.sub(lambda m: {"0": "o", "1": "i", "5": "s"}[m.group()], str(text))
    s = re.sub(r"(?<=[A-Za-z])\(", " (", s)                          # 'CONNARITINE(75 MG)'
    s = _PHARMACOPOEIA.sub(" ", _DOSE.sub(" ", s))
    s = re.sub(r"[^A-Za-z0-9\- ]+", " ", s)
    s = " ".join(w for w in s.split() if not w.isdigit())
    return " ".join(normalize_ingredient(s).split()).strip(" -")


def split_chunks(text: str) -> list[str]:
    """Ingredient parts of a printed composition, doses removed, blanks dropped."""
    return [c for c in (clean_chunk(p) for p in _SPLIT.split(str(text))) if c]


def comparison_key(ingredient: str) -> str:
    """Name used to compare two compositions: salt words removed, vitamin names unified."""
    b = base_ingredient(ingredient)
    return VITAMIN_ALIASES.get(b, VITAMIN_ALIASES.get(ingredient, b))


OWN_MIN = 80               # OCR-tolerant match against the ingredients of the brand on the line above only
# letters OCR engines confuse with each other, mapped to one letter before the OCR-tolerant comparison
_OCR_PAIRS = (("rn", "m"), ("vv", "w"), ("cl", "d"))
_OCR_FOLD = str.maketrans("lj1!|o0tz25ecvq9", "iiiiiiizzzzccugg")


def ocr_fold(s: str) -> str:
    """'connaritine' -> 'cinnarizinc' and 'cinnarizine' -> 'cinnarizinc': i/l/1/o/0, t/z/2/s, e/c, u/v, g/q/9,
    rn/m, vv/w and cl/d count as the same letter."""
    s = s.lower()
    for a, b in _OCR_PAIRS:
        s = s.replace(a, b)
    return s.translate(_OCR_FOLD)


def own_match(chunk: str, own) -> str:
    """The brand's own ingredient that ``chunk`` is an OCR misreading of ('connaritine' -> 'cinnarizine'), or ''.

    Used only for the brand on the line above, never against the whole catalogue: rapidfuzz ratio >= OWN_MIN
    on the plain or the OCR-folded spelling (names shorter than 5 letters must match exactly).
    """
    if len(chunk) < 5:
        return ""
    best, score = "", 0.0
    for ing in own:
        r = max(fuzz.ratio(chunk, ing), fuzz.ratio(ocr_fold(chunk), ocr_fold(ing)))
        if r > score:
            best, score = ing, r
    return best if score >= OWN_MIN else ""


class IngredientVocab:
    """The catalogue's ingredient names (plus the vitamin aliases), for recognising printed ingredients."""

    def __init__(self, names):
        self.names = {n for n in names if n} | set(VITAMIN_ALIASES) | set(VITAMIN_ALIASES.values())
        self.by_base = {base_ingredient(n): n for n in sorted(self.names)}
        self._long = sorted(n for n in self.names if len(n) >= 6)

    def lookup(self, chunk: str) -> str:
        """Catalogue name for a cleaned chunk, or '' if it is not a known ingredient."""
        if not chunk:
            return ""
        if chunk in self.names:
            return chunk
        if base_ingredient(chunk) in self.by_base:
            return self.by_base[base_ingredient(chunk)]
        if len(chunk) < 6:
            return ""
        best = process.extractOne(chunk, self._long, scorer=fuzz.ratio, score_cutoff=FUZZY_MIN)
        return best[0] if best else ""

    def read(self, text: str, own=()) -> tuple[list[str], list[str]]:
        """(recognised ingredients, unrecognised parts) of a printed composition; ``own``: the ingredients of
        the brand it is printed under, also matched with OCR errors (``own_match``)."""
        known, unknown = [], []
        for c in split_chunks(text):
            hit = self.lookup(c) or own_match(c, own)
            if hit and hit not in known:
                known.append(hit)
            elif not hit:
                unknown.append(c)
        return known, unknown


def differs(printed: list[str], unknown: list[str], catalogue: str) -> bool:
    """True if the printed composition clearly differs from the catalogue composition ('a + b'):
    a recognised printed ingredient is not in the catalogue composition.

    Fewer printed ingredients is not called different: on the real printed prescriptions OCR often
    reads only part of a composition, or the rest is in another segment ("HALOBETASOL" with
    "0.05+SALICYLIC ACID 3%" elsewhere). Unrecognised parts (OCR noise, a name missing from our
    ingredient list) never cause a note. ``unknown`` is accepted for the callers' records only.
    """
    if not printed or not catalogue:
        return False
    p = {comparison_key(i) for i in printed}
    c = {comparison_key(i.strip()) for i in catalogue.split(" + ") if i.strip()}
    return bool(p - c)
