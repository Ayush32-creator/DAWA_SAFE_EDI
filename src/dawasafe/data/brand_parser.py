"""Split an Indian product name into brand stem, variant, strength and form.

    "Augmentin 625 Duo Tablet"   -> stem augmentin, variant duo, strength 625, form tablet
    "Ciplar Plus 10 Tablet SR"   -> stem ciplar, variant plus sr, strength 10, form tablet
    "Pan-D Capsule"              -> stem pan, variant d, form capsule
    "Bro-Zedex SF Syrup"         -> stem brozedex, variant sf, form syrup
    "Human Insulatard 40IU/ml Suspension for Injection"
                                 -> stem humaninsulatard, strength 40iu/ml,
                                    form suspension for injection

Product names in the A-Z table follow the pattern
    brand-words [variant codes] [strength] [form words] [release suffix]
Rules (derived from token statistics of the A-Z names, see the Phase 2 EDA):

1. Tokens are classified as strength (numbers, number+unit), form (dosage
   form, route, flavour), or brand tokens. Everything after the first
   strength/form token is not part of the brand, except variant codes
   (e.g. the release suffix in "Tablet SR"), which go to ``variant``.
2. Hyphenated tokens are split when the part after the hyphen is a variant
   code ("Pan-D") or a number ("Soliten-5"); otherwise the parts are joined
   ("Bro-Zedex" -> brozedex). A first part of 1-2 letters is always joined
   to the next ("Ab-Can" -> abcan, "R-Cin" -> rcin).
3. Among brand tokens, the first is the stem. A later token is a variant if
   it is in VARIANT_WORDS or is a short code (<= 3 characters, e.g. D, CV,
   DSR, M2); longer words continue a multi-word stem ("Human Insulatard").
   A first token of 1-2 characters is joined to the next word ("R Col").
4. "sugar free" is mapped to the variant "sf".
5. The first token always starts the brand unless it is a pure number, even
   if it is also a form word ("And 25mg Injection", "Pen..."). 

``stem`` is lowercase alphanumerics only (the key used for similarity);
``stem_display`` keeps the original words. Known limitation: numeric brand
suffixes such as "Doxy-1" are read as strength.
"""
from __future__ import annotations

import re

# Meaningful variant words longer than 3 characters (shorter codes are
# recognised by length). Includes the CLAUDE.md list: Plus, Forte, Duo, DDS ...
VARIANT_WORDS = {
    "plus", "forte", "duo", "trio", "kid", "kids", "junior", "gold", "spas", "clav", "cold",
    "beta", "fast", "xtra", "extra", "baby", "infant", "paed", "mini", "max", "dsr", "lsr",
    "dds", "total", "active", "advance", "ultra", "lite", "neo", "new",
}
# release / formulation suffixes that usually follow the form word ("Tablet SR")
RELEASE_SUFFIXES = {"sr", "er", "md", "pr", "cr", "xl", "mr", "xr", "dr", "dt", "ir", "tr", "vt",
                    "od", "ds", "la", "cd", "rt", "sf"}

FORM_WORDS = {
    # dosage forms
    "tablet", "tablets", "tab", "capsule", "capsules", "cap", "injection", "inj", "infusion",
    "syrup", "suspension", "drop", "drops", "cream", "gel", "ointment", "lotion", "solution",
    "soap", "spray", "powder", "expectorant", "kit", "shampoo", "inhaler", "wash", "vaccine",
    "liquid", "sachet", "suppository", "granules", "rotacap", "rotacaps", "strip", "patch",
    "combipack", "respules", "respule", "gargle", "respicap", "paint", "combikit", "transcaps",
    "softgel", "softgels", "lozenges", "lozenge", "emulsion", "paste", "elixir", "linctus",
    "vial", "pfs", "prefilled", "syringe", "pen", "cartridge", "penfill", "mouthwash",
    "dusting", "toothpaste", "jelly", "serum", "foam", "film", "pessary", "enema", "oil",
    "concentrate", "redicap", "redicaps", "insta", "cool", "pack", "each", "unitdose", "dose",
    # route / form qualifiers
    "oral", "eye", "ear", "nasal", "mouth", "vaginal", "ophthalmic", "topical", "dry", "soft",
    "gelatin", "chewable", "dispersible", "effervescent", "for", "and", "with", "in", "of",
    "sublingual", "rectal", "intravenous", "iv", "im",
    # flavours
    "orange", "mango", "strawberry", "mint", "pineapple", "fruit", "raspberry", "lemon",
    "vanilla", "chocolate", "cherry", "banana", "butterscotch", "apple", "grape", "peppermint",
    "elaichi", "flavour", "flavor", "mixed", "tutti", "frutti", "kesar", "rose", "honey",
}
# unit words that follow a number ("40 mg", "0.5 %", "w/v")
UNIT_WORDS = {"mg", "mcg", "g", "gm", "ml", "iu", "%", "w/v", "w/w", "v/v", "kg", "l",
              "lac", "million", "mu", "units", "unit", "each", "u"}

# a number with an optional unit suffix, possibly a ratio: 500mg, 40iu/ml, 0.3%, 1%w/v, 25/12.5.
# The letters after the number must be a unit, so codes such as '3d' are not strength.
_UNIT = r"(?:mg|mcg|µg|gm|g|ml|iu|kg|l|%|u|mu|au|k|lac|million|units?|w/v|w/w|v/v)"
_NUMBERISH = re.compile(rf"^\(?[\d.,]+{_UNIT}{{0,2}}(?:/[\d.]*{_UNIT}{{0,2}})*\)?$")
_HAS_DIGIT = re.compile(r"\d")
_NUM_CODE = re.compile(r"^([\d.,]+)([a-z]+)$")      # '200sr', '3d', '8t'


def _split_number_code(tok: str) -> list[str]:
    """A digit-led token that is not a strength is never part of the stem.

    '200sr' -> ['200', 'sr'] (strength + release code); a single digit plus
    letters ('3d', '7d', '8t') is kept whole as a variant code.
    """
    m = _NUM_CODE.match(tok)
    if not m or _NUMBERISH.match(tok):
        return [tok]
    num, code = m.groups()
    return [tok] if len(num) == 1 else [num, code]


def _join_strength(parts: list[str]) -> str:
    """'40','mg/2.5','mg' -> '40mg/2.5mg'; separate numbers keep a space ('3 25/12.5')."""
    out = ""
    for p in parts:
        glue = (not out or out.endswith("/") or p.startswith("/") or p in UNIT_WORDS
                or (not p[0].isdigit() and p[0] != "("))
        out += p if glue else " " + p
    return out


def _clean(tok: str) -> str:
    return tok.strip().strip("(),;:").lower()


def _is_strength(t: str, after_number: bool = False) -> bool:
    """Strength token. A bare unit word ('mg', 'l', 'g') counts only right after a number,
    so 'Esosam L' and 'Cob-L' keep 'l' as a variant code."""
    return bool(_NUMBERISH.match(t)) or (t in UNIT_WORDS and after_number) or (
        bool(_HAS_DIGIT.search(t)) and ("/" in t or t.endswith(("mg", "mcg", "ml", "iu", "%", "gm"))))


def _is_variant_code(t: str) -> bool:
    """Short alphanumeric code (D, CV, DSR, M2, G1) or a known variant word."""
    if t in VARIANT_WORDS or t in RELEASE_SUFFIXES:
        return True
    return 1 <= len(t) <= 3 and t.isalnum() and t[0].isalpha()


def _split_hyphens(tok: str) -> list[str]:
    """Split 'Pan-D' -> ['pan', 'd']; join 'Bro-Zedex' -> ['brozedex'], 'Ab-Can' -> ['abcan']."""
    parts = [p for p in tok.split("-") if p]
    if len(parts) <= 1:
        return parts
    out = [parts[0]]
    for p in parts[1:]:
        prev = out[-1]
        if len(prev) <= 2 and prev.isalpha() and len(out) == 1:
            out[-1] = prev + p                       # 'ab'+'can', 'r'+'cin'
        elif p[:1].isdigit() or _is_strength(p) or _is_variant_code(p):
            out.append(p)                            # 'pan','d'  /  'soliten','5'  /  'aciset','7d'
        else:
            out[-1] = prev + p                       # 'bro'+'zedex'
    return out


def parse_name(name: str) -> dict:
    """Parse one product name. Returns stem, stem_display, variant, strength, form."""
    raw = re.sub(r"\s+", " ", str(name)).strip()
    low = re.sub(r"\bsugar[\s-]*free\b", " SF ", raw, flags=re.I)
    tokens = []
    # 'Eye/Ear' -> 'Eye Ear': a slash between words (no digits) separates words
    low = " ".join(t.replace("/", " ") if "/" in t and not _HAS_DIGIT.search(t)
                   and t.lower() not in UNIT_WORDS else t
                   for t in low.split(" "))
    for t in low.split(" "):
        c = _clean(t)
        if not c:
            continue
        parts = _split_hyphens(c) if "-" in c and not _NUMBERISH.match(c) else [c]
        for p in parts:
            tokens.extend(_split_number_code(p) if p[:1].isdigit() else [p])

    brand, variant, strength, form = [], [], [], []
    in_brand = True
    prev_strength = False
    for k, t in enumerate(tokens):
        is_str = k > 0 and _is_strength(t, after_number=prev_strength)
        prev_strength = is_str
        if k == 0 and not _NUMBERISH.match(t):
            brand.append(t)                          # the first token always starts the brand ('And', 'Pen')
        elif is_str or (k == 0 and _NUMBERISH.match(t)):
            strength.append(t)
            in_brand = False
        elif t in FORM_WORDS:
            form.append(t)
            in_brand = False
        elif in_brand and not t[:1].isdigit():
            brand.append(t)
        elif in_brand:
            variant.append(t)                        # digit-led code such as '3d': never part of the stem
            in_brand = False
        elif _is_variant_code(t):
            variant.append(t)                        # e.g. release suffix after the form word
        else:
            form.append(t)                           # rare trailing words ("bottle", "refill")

    stem_tokens, brand_variants = [], []
    for i, t in enumerate(brand):
        if i == 0:
            stem_tokens.append(t)
        elif len(stem_tokens) == 1 and len(stem_tokens[0]) <= 2 and not brand_variants \
                and t.isalpha() and len(t) >= 2:
            stem_tokens.append(t)                    # 'r col', 'b long'
        elif _is_variant_code(t) or brand_variants:
            brand_variants.append(t)                 # once a variant starts, the rest is variant
        else:
            stem_tokens.append(t)                    # multi-word brand
    stem = re.sub(r"[^a-z0-9]", "", "".join(stem_tokens))
    return {
        "stem": stem,
        "stem_display": " ".join(stem_tokens),
        "variant": " ".join(brand_variants + variant),
        "strength": _join_strength(strength),
        "form": " ".join(form),
    }
