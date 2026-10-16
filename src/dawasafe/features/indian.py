"""Indian-pronunciation-aware normalisation of brand names (feature group C).

``indian_normalize(name)`` rewrites a lowercase brand stem so that spellings
which sound the same in common Indian English pronunciation become the same
string, e.g. Zincovit / Jincovit -> "jinkovit", Phenergan / Fenergan ->
"fenergan". Similarity features (groups A and B) are then computed again on
the normalised strings; the RQ3 ablation removes these features.

The rules are an ordered list (RULES); each entry is (regex, replacement,
explanation). Order matters: longer patterns come first ("ph" before "h",
"ck" before "c", "c" before e/i/y before plain "c"), and doubled letters are
collapsed last. The rules model common pan-Indian merges only, not regional
accents (a stated limitation).
"""
from __future__ import annotations

import re

RULES: list[tuple[str, str, str]] = [
    (r"ph", "f", "aspirated 'ph' is commonly said and heard as /f/ (Phenergan ~ Fenergan)"),
    (r"ck", "k", "'ck' is a plain /k/ sound"),
    (r"sh", "s", "/ʃ/ and /s/ are merged by many speakers (e.g. Bengali, some Hindi varieties)"),
    (r"th", "t", "English /θ/ is realised as dental /t̪/, so 'th' sounds like 't'"),
    (r"ee|ea|ie", "i", "long-i spellings all give /iː/; vowel length is weakly marked"),
    (r"oo|ou", "u", "long-u spellings give /uː/"),
    (r"x", "ks", "'x' is pronounced /ks/"),
    (r"q", "k", "'q(u)' is pronounced with /k/"),
    (r"c(?=[eiy])", "s", "soft 'c' before e/i/y is /s/"),
    (r"c", "k", "hard 'c' is /k/"),
    (r"w", "v", "/w/ and /v/ merge into one labiodental sound /ʋ/"),
    (r"z", "j", "/z/ is often realised as /dʒ/ ('j') by Hindi speakers"),
    (r"y$", "i", "final 'y' is /i/"),
    (r"(.)\1+", r"\1", "double letters are not pronounced longer"),
]

_COMPILED = [(re.compile(p), r) for p, r, _ in RULES]


def indian_normalize(name: str) -> str:
    """Apply RULES in order to a brand name (lowercased; non-letters are kept as they are)."""
    s = str(name).lower()
    for pat, rep in _COMPILED:
        s = pat.sub(rep, s)
    return s
