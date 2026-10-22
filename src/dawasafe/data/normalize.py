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

# Curated spelling/synonym map to one canonical name (the INN) per ingredient.
# Built in Phase 2 from the A-Z ingredient vocabulary (1,710 names): entries are
# the BAN/older Indian spellings and typos that occur in A-Z, plus US (USAN) names
# used by ISMP and the ground-truth sources. Applied after lowercasing.
# Deliberately NO automatic fuzzy merging: every near-duplicate pair in A-Z
# (fuzzy ratio >= 92) is two different drugs, e.g. arteether/artemether,
# vitamin b12/b2, interferon alpha 2a/2b, potassium citrate/nitrate.
INGREDIENT_SYNONYMS = {
    # spellings found in A-Z
    "amoxycillin": "amoxicillin",
    "tazobactum": "tazobactam",            # A-Z typo
    "adrenaline": "epinephrine",
    "noradrenaline": "norepinephrine",
    "phenobarbitone": "phenobarbital",
    "thyroxine": "levothyroxine",
    "flupenthixol": "flupentixol",
    "vitamin d3": "cholecalciferol",
    "vitamin c": "ascorbic acid",
    "clavulanate": "clavulanic acid",
    # other BAN / Indian spellings
    "frusemide": "furosemide",
    "lignocaine": "lidocaine",
    "ethinyloestradiol": "ethinylestradiol",
    "ethinyl estradiol": "ethinylestradiol",
    "oestradiol": "estradiol",
    "pentoxiphylline": "pentoxifylline",
    "amphotericin-b": "amphotericin b",
    "dothiepin": "dosulepin",
    "benzhexol": "trihexyphenidyl",
    "mecobalamin": "methylcobalamin",
    "n-acetylcysteine": "acetylcysteine",
    "simeticone": "simethicone",
    "oxethazaine": "oxetacaine",
    "busulphan": "busulfan",
    "cephalexin": "cefalexin",
    # US names (USAN) -> INN
    "acetaminophen": "paracetamol",
    "paracetamol/acetaminophen": "paracetamol",   # A-Z spelling (data_issues row 50)
    # A-Z slash spellings of one drug (data_issues row 52); insulin: same type only, never across types
    "methylcobalamin/mecobalamin": "methylcobalamin",
    "ursodeoxycholic acid/ursodiol": "ursodeoxycholic acid",
    "human insulin/soluble insulin": "human insulin",      # soluble = regular human insulin (Actrapid, R)
    "insulin isophane/nph": "insulin isophane",            # NPH = isophane insulin (Insulatard, N)
    "albuterol": "salbutamol",
    "levalbuterol": "levosalbutamol",
    "glyburide": "glibenclamide",
    "meperidine": "pethidine",
    "cyclosporine": "ciclosporin",
    "rifampin": "rifampicin",
    "norethindrone": "norethisterone",
    "clomifene": "clomiphene",
    "glyceryl trinitrate": "nitroglycerin",
}

# Salt / ester words removed for the base-drug key (metoprolol succinate ->
# metoprolol), only when another word remains (potassium citrate stays).
SALT_WORDS = {
    "hydrochloride", "hcl", "hydrobromide", "sodium", "potassium", "calcium", "magnesium",
    "succinate", "tartrate", "oxalate", "maleate", "fumarate", "mesylate", "mesilate",
    "besylate", "besilate", "citrate", "acetate", "phosphate", "sulfate", "bromide",
    "butylbromide", "medoxomil", "proxetil", "axetil", "dipropionate", "propionate",
    "monohydrate", "dihydrate", "trihydrate", "decanoate", "valerate", "furoate",
    "disodium", "dihydrochloride", "lactate", "gluconate", "carbonate", "chloride",
    "nitrate", "hyclate", "stearate", "palmitate", "pamoate", "embonate", "tosylate",
    "xinafoate", "trometamol", "tromethamine", "estolate", "ethylsuccinate", "acetonide",
    "micronized", "micronised", "anhydrous", "dried", "base",
}


def normalize_ingredient(name: str) -> str:
    """Canonical ingredient name: lowercase, no brackets, 'sulph'->'sulf', synonym map.

    >>> normalize_ingredient("Amoxycillin  (500mg)")
    'amoxicillin'
    >>> normalize_ingredient("Magnesium Sulphate")
    'magnesium sulfate'
    """
    s = re.sub(r"\([^)]*\)", " ", str(name)).lower()
    s = re.sub(r"\s+", " ", s).strip(" ,;.")
    s = s.replace("sulph", "sulf")
    return INGREDIENT_SYNONYMS.get(s, s)


def base_ingredient(name: str) -> str:
    """Drop salt/ester words from a normalised ingredient: 'metoprolol succinate' -> 'metoprolol'."""
    words = name.split()
    kept = [w for w in words if w not in SALT_WORDS]
    return " ".join(kept) if kept else name


_QUALIFIER_RE = re.compile(r"\((?:verify|likely|as published|\+\?)\)", re.I)


def parse_kaggle_ingredient(text: str) -> str:
    """'Olmesartan Medoxomil (20mg)' -> 'olmesartan medoxomil' (dose dropped)."""
    return normalize_ingredient(text)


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
            out.append(normalize_ingredient(p))
    return out


def gt_generic_qualifier(text: str | float | None) -> str:
    """Return 'verify', 'likely' or '' for a ground-truth generic cell."""
    s = str(text).lower() if isinstance(text, str) else ""
    if "(verify)" in s:
        return "verify"
    if "(likely)" in s:
        return "likely"
    return ""
