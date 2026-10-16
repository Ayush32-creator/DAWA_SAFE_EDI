"""Composition parsing: ingredient set + separate dose information.

A-Z stores up to two ingredients ("Amoxycillin  (500mg)", "Clavulanic Acid
(125mg)"); mohneesh7 stores one string ("Amoxycillin (500mg) + Clavulanic
Acid (125mg)"). Both are parsed into a list of (ingredient, dose) with
canonical ingredient names (see normalize.normalize_ingredient).

Keys produced for a product:
    ingredients        canonical names, sorted, joined with ' + '
    base_ingredients   same, salt/ester words removed ('metoprolol succinate' -> 'metoprolol')
    doses              'ingredient dose' parts in the same order, joined with ' + '
    n_ingredients      number of distinct ingredients
"""
from __future__ import annotations

import re

from dawasafe.data.normalize import base_ingredient, normalize_ingredient

_DOSE_RE = re.compile(r"\(([^()]*\d[^()]*)\)")   # last bracket containing a digit is the dose


def parse_part(text: str) -> tuple[str, str]:
    """'Amoxycillin  (500mg)' -> ('amoxicillin', '500mg'); 'Progesterone (Natural Micronized) (25mg)'
    -> ('progesterone', '25mg')."""
    doses = _DOSE_RE.findall(str(text))
    dose = re.sub(r"\s+", "", doses[-1]).lower() if doses else ""
    return normalize_ingredient(text), dose


def parse_parts(parts: list) -> list[tuple[str, str]]:
    """Parse several raw parts, dropping blanks; duplicates keep the first dose."""
    seen, out = set(), []
    for p in parts:
        if not isinstance(p, str) or not p.strip():
            continue
        ing, dose = parse_part(p)
        if ing and ing not in seen:
            seen.add(ing)
            out.append((ing, dose))
    return out


def split_imd(salt_composition: str) -> list[tuple[str, str]]:
    """Split a mohneesh7 'A (x) + B (y)' string. '+' inside brackets is not a separator."""
    if not isinstance(salt_composition, str):
        return []
    parts, depth, cur = [], 0, ""
    for ch in salt_composition:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(depth - 1, 0)
        if ch == "+" and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    return parse_parts(parts)


def composition_keys(pairs: list[tuple[str, str]]) -> dict:
    """Build the composition keys for one product from (ingredient, dose) pairs."""
    pairs = sorted(pairs)
    return {
        "ingredients": " + ".join(i for i, _ in pairs),
        "base_ingredients": " + ".join(sorted({base_ingredient(i) for i, _ in pairs})),
        "doses": " + ".join(f"{i} {d}".strip() for i, d in pairs),
        "n_ingredients": len(pairs),
    }
