"""Name and composition normalisation shared across phases.

Phase 1 uses these to match ground-truth brands to the Kaggle tables. Phase 2
will extend them (full stem/variant extraction, a larger ingredient spelling
map), so keep the functions small and well tested.
"""
from __future__ import annotations

import re

# Dosage-form and packaging words removed from product names when building
# match keys. Release/variant suffixes (SR, XR, MR, OD, DT, DS, Plus, Forte,
# -D, -H, ...) are deliberately NOT here: Pan vs Pan-D is itself a risk.
FORM_WORDS = {
    "tablet", "tablets", "tab", "tabs", "capsule", "capsules", "cap", "caps",
    "injection", "inj", "infusion", "vial", "syrup", "syp", "suspension", "susp",
    "drop", "drops", "cream", "gel", "ointment", "oint", "solution", "soln",
    "respules", "respule", "inhaler", "rotacap", "rotacaps", "lotion", "powder",
    "sachet", "oral", "spray", "nasal", "eye", "ear", "softgel", "softgels",
    "liquid", "emulsion", "granules", "lozenges", "paste", "shampoo", "soap",
    "for", "and", "pfs",
}

# number + optional unit, including ratios like 100mg/500mg or 0.05%w/v
_STRENGTH_WITH_UNIT = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|µg|gm|g|ml|iu|kg|%|w/v|w/w|lac|million)"
    r"(?:\s*/\s*\d*(?:\.\d+)?\s*(?:mg|mcg|µg|gm|g|ml|iu|kg|%|w/v|w/w)?)*(?![a-z])"
)
_BARE_NUMBER = re.compile(r"(?<![a-z0-9])\d+(?:\.\d+)?(?:\s*/\s*\d+(?:\.\d+)?)*(?![a-z0-9])")


def _base(name: str) -> str:
    """Lowercase, drop form words and number+unit strength tokens; keep separators as spaces."""
    s = str(name).lower()
    s = _STRENGTH_WITH_UNIT.sub(" ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " ".join(t for t in s.split() if t not in FORM_WORDS)


def key_alnum(name: str) -> str:
    """Match key that keeps bare numbers glued to the brand.

    'Ac-2' -> 'ac2', 'Doxy-1 Capsule' -> 'doxy1', 'Ciplar 10mg' -> 'ciplar',
    'Ciplar 10 Tablet' -> 'ciplar10'.
    """
    return _base(name).replace(" ", "")


def key_nonum(name: str) -> str:
    """Match key with every number removed.

    'Ciplar 10 Tablet' -> 'ciplar', 'Taxim-O 200' -> 'taximo',
    'Augmentin 625 Duo Tablet' -> 'augmentinduo'.
    """
    s = _BARE_NUMBER.sub(" ", _base(name))
    return re.sub(r"\s+", "", s)


# ---------------------------------------------------------------- ingredients

# Small spelling/synonym map (Indian vs international names). Applied after
# lowercasing. Phase 2 extends this to the top ~100 ingredients.
INGREDIENT_SYNONYMS = {
    "amoxycillin": "amoxicillin",
    "clavulanate": "clavulanic acid",
    "acetaminophen": "paracetamol",
    "albuterol": "salbutamol",
    "levalbuterol": "levosalbutamol",
    "frusemide": "furosemide",
    "glyburide": "glibenclamide",
    "thyroxine": "levothyroxine",
    "ethinyloestradiol": "ethinyl estradiol",
    "ethinylestradiol": "ethinyl estradiol",
    "vitamin d3": "cholecalciferol",
    "vitamin c": "ascorbic acid",
    "pentoxiphylline": "pentoxifylline",
    "amphotericin-b": "amphotericin b",
}

_QUALIFIER_RE = re.compile(r"\((?:verify|likely|as published|\+\?)\)", re.I)


def parse_kaggle_ingredient(text: str) -> str:
    """'Olmesartan Medoxomil (20mg)' -> 'olmesartan medoxomil' (dose dropped)."""
    s = re.sub(r"\([^)]*\)", " ", str(text)).lower()
    s = re.sub(r"\s+", " ", s).strip()
    return INGREDIENT_SYNONYMS.get(s, s)


def parse_gt_generic(text: str | float | None) -> list[str]:
    """Split a ground-truth generic ('Amlodipine+Atenolol (likely)') into ingredients.

    Qualifiers '(verify)', '(likely)', '(as published)', '(+?)' are removed;
    a value that is only '(verify)' returns []. Doses such as '1mg' are dropped.
    """
    if text is None or (isinstance(text, float)) or not str(text).strip():
        return []
    s = _QUALIFIER_RE.sub(" ", str(text))
    out = []
    for part in s.split("+"):
        p = _STRENGTH_WITH_UNIT.sub(" ", part.lower())
        p = re.sub(r"[^a-z0-9\- ]+", " ", p)
        p = re.sub(r"\s+", " ", p).strip()
        if p:
            out.append(INGREDIENT_SYNONYMS.get(p, p))
    return out


def gt_generic_qualifier(text: str | float | None) -> str:
    """Return 'verify', 'likely' or '' for a ground-truth generic cell."""
    s = str(text).lower() if isinstance(text, str) else ""
    if "(verify)" in s:
        return "verify"
    if "(likely)" in s:
        return "likely"
    return ""
