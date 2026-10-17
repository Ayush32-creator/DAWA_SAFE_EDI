"""Which catalogue stems are brand names, and which are generic names (Phase 4 audit, team decision 2026-10-18).

Generic-chain products ("DavaIndia Gliclazide+Metformin", "Genericart Bisacodyl")
and plain generic-name products ("Tramadol Hydrochloride") have stems that
contain the drug's own name. Confusions between them are real generic-name
confusions (gliclazide/glipizide), but not brand-name confusion, so the audit
reports them in a separate section and keeps its main tables to brand names.

Rule: a stem is *generic-named* if a word of its display form (letters only,
at least 5 letters) is a word of its own primary ingredients.
'Pantocid' (pantoprazole) is a brand; 'Davaindia Pantoprazole' is generic-named.
"""
from __future__ import annotations

import re

MIN_WORD = 5
_WORD = re.compile(r"[a-z]{%d,}" % MIN_WORD)


def generic_named(stem_display: str, primary_ingredients: str) -> bool:
    """True if the stem's display name contains one of its own ingredient names."""
    tokens = set(_WORD.findall(str(stem_display).lower()))
    words = {w for part in str(primary_ingredients).split(" + ") for w in part.split() if len(w) >= MIN_WORD}
    return bool(tokens & words)
