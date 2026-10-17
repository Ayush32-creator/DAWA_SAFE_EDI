"""Name pairs -> feature rows, computed exactly as for the catalogue (Phase 3).

Every name is reduced to a *unit* (stem, variant) with the brand parser
("Augmentin 625 Duo" -> ('augmentin', 'duo')), and the 32 features are
computed on the stems with the variant flags from the units, so ISMP names,
ground-truth brands and catalogue stems all go through the same code.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from dawasafe.data.brand_parser import parse_name
from dawasafe.features.pairwise import FEATURES, FeatureBuilder

INDIAN_FEATURES = [f for f in FEATURES if f.startswith("ind_")]
NO_INDIAN_FEATURES = [f for f in FEATURES if not f.startswith("ind_")]
# features that depend on name length or on how much of the name is shared at the
# edges: watched in SHAP as possible "name style" shortcuts (ISMP vs Indian names)
LENGTH_STYLE_FEATURES = ["len_diff", "ind_len_diff", "prefix", "suffix", "ind_prefix", "ind_suffix"]


def unit_of(name: str) -> tuple[str, str]:
    """(stem, variant) of a product or drug name; the stem falls back to the letters of the name."""
    p = parse_name(name)
    stem = p["stem"] or "".join(ch for ch in str(name).lower() if ch.isalnum())
    return stem, p["variant"]


def unit_features(stem_a, variant_a, stem_b, variant_b) -> pd.DataFrame:
    """Feature table (FEATURES columns) for aligned unit pairs."""
    stem_a, stem_b = [str(s) for s in stem_a], [str(s) for s in stem_b]
    uniq = sorted(set(stem_a) | set(stem_b))
    pos = {s: i for i, s in enumerate(uniq)}
    fb = FeatureBuilder(uniq)
    f = fb.compute(np.array([pos[s] for s in stem_a]), np.array([pos[s] for s in stem_b]),
                   [str(v) for v in variant_a], [str(v) for v in variant_b])
    return pd.DataFrame({k: np.asarray(v, dtype=np.float32) for k, v in f.items()})[FEATURES]


def name_features(names_a, names_b) -> pd.DataFrame:
    """Units and features for aligned name pairs (columns stem_a, variant_a, stem_b, variant_b + FEATURES)."""
    ua, ub = [unit_of(n) for n in names_a], [unit_of(n) for n in names_b]
    units = pd.DataFrame({"stem_a": [u[0] for u in ua], "variant_a": [u[1] for u in ua],
                          "stem_b": [u[0] for u in ub], "variant_b": [u[1] for u in ub]})
    feats = unit_features(units.stem_a, units.variant_a, units.stem_b, units.variant_b)
    return pd.concat([units, feats], axis=1)


def unordered_key(stem_a: str, variant_a: str, stem_b: str, variant_b: str) -> tuple:
    """Order-free key of a unit pair: (A, B) and (B, A) map to the same key."""
    return tuple(sorted([(stem_a, variant_a), (stem_b, variant_b)]))
