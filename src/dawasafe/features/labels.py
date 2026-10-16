"""Composition labels for candidate pairs (Phase 3). Not model inputs.

They describe *what is inside* each name, for danger scoring (Phase 4) and for
evaluation; the confusability model never sees them.

Profiles
--------
A stem (cross-stem pairs) or a stem+variant unit (extension pairs) can cover
many products. Its profile uses its live (not discontinued) products when it
has any, otherwise all of them:
    primary_ingredients  most common salt-free ingredient set (base_ingredients)
    primary_doses        most common dose string among products with that set
    primary_class        most common therapeutic class among those products
    primary_action       most common action class (may be '')
    high_alert           ISMP high-alert item matched by any product with the
                         primary ingredient set ('' if none)
    any_high_alert       any product of the stem/unit is high-alert
    n_compositions       number of distinct ingredient sets

Pair labels (CLAUDE.md danger levels, from least to most dangerous)
-------------------------------------------------------------------
    label_relation   same_composition | same_ingredients_diff_dose |
                     diff_ingredients_same_class | different_class |
                     diff_ingredients_class_unknown
    label_ingredient_jaccard   overlap of the two primary ingredient sets
    label_same_action_class    1 / 0 / NA (unknown)
    label_high_alert_a/b, label_either_high_alert
    label_any_high_alert       any product on either side is high-alert
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from dawasafe.risk.high_alert import HighAlertMatcher

RELATIONS = ["same_composition", "same_ingredients_diff_dose", "diff_ingredients_same_class",
             "different_class", "diff_ingredients_class_unknown"]


def product_high_alert(brands: pd.DataFrame, matcher: HighAlertMatcher | None = None) -> pd.Series:
    """ISMP high-alert item per product ('' if none). Matching is cached per distinct input."""
    matcher = matcher or HighAlertMatcher()
    cols = ["ingredients", "action_class", "chemical_class", "therapeutic_class", "form"]
    keys = brands[cols].astype(str)
    uniq = keys.drop_duplicates()
    uniq["ha"] = [matcher.match(*r) for r in uniq.itertuples(index=False)]
    return keys.merge(uniq, on=cols, how="left")["ha"].fillna("").set_axis(brands.index)


def _mode(s: pd.Series) -> str:
    s = s.dropna().astype(str)
    s = s[(s != "") & (s != "nan")]
    return s.value_counts().index[0] if len(s) else ""


def build_profiles(brands: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Profile per group (by=['stem'] or ['stem', 'variant']); see module docstring."""
    b = brands.loc[~brands["is_junk"] & ~brands["is_exact_duplicate"],
                   by + ["is_discontinued", "base_ingredients", "doses", "therapeutic_class",
                         "action_class", "high_alert"]].copy()
    for c in by:
        b[c] = b[c].astype(str)
    has_live = (~b["is_discontinued"]).groupby([b[c] for c in by]).transform("any")
    use = b[~b["is_discontinued"] | ~has_live]
    use = use.assign(base_ingredients=use["base_ingredients"].astype(str))
    # primary ingredient set per group: most frequent (ties broken alphabetically)
    cnt = use.groupby(by + ["base_ingredients"]).size().rename("n").reset_index()
    cnt = cnt.sort_values(by + ["n", "base_ingredients"], ascending=[True] * len(by) + [False, True])
    prim = cnt.drop_duplicates(by).set_index(by)["base_ingredients"].rename("primary_ingredients")
    use = use.join(prim, on=by)
    p = use[use["base_ingredients"] == use["primary_ingredients"]]
    g = p.groupby(by)
    prof = pd.DataFrame({
        "primary_ingredients": prim,
        "primary_doses": g["doses"].agg(_mode),
        "primary_class": g["therapeutic_class"].agg(_mode),
        "primary_action": g["action_class"].agg(_mode),
        "high_alert": g["high_alert"].agg(lambda s: next((x for x in s if x), "")),
    })
    allg = b.groupby(by)
    prof["any_high_alert"] = allg["high_alert"].agg(lambda s: bool((s != "").any()))
    prof["n_compositions"] = allg["base_ingredients"].nunique()
    return prof.fillna("").reset_index()


def relation(ing_a: str, ing_b: str, dose_a: str, dose_b: str, cls_a: str, cls_b: str) -> str:
    """Composition relation of two profiles (labels ordered by increasing danger)."""
    if ing_a and ing_a == ing_b:
        return "same_composition" if dose_a == dose_b else "same_ingredients_diff_dose"
    if cls_a and cls_b:
        return "diff_ingredients_same_class" if cls_a == cls_b else "different_class"
    return "diff_ingredients_class_unknown"


def _jaccard(a: str, b: str) -> float:
    sa, sb = set(filter(None, a.split(" + "))), set(filter(None, b.split(" + ")))
    return len(sa & sb) / len(sa | sb) if sa | sb else np.nan


def pair_labels(pa: pd.DataFrame, pb: pd.DataFrame) -> dict[str, np.ndarray]:
    """Labels for aligned profile rows pa[k] vs pb[k] (same length, same columns)."""
    ia, ib = pa["primary_ingredients"].to_numpy(), pb["primary_ingredients"].to_numpy()
    da, db = pa["primary_doses"].to_numpy(), pb["primary_doses"].to_numpy()
    ca, cb = pa["primary_class"].to_numpy(), pb["primary_class"].to_numpy()
    aa, ab = pa["primary_action"].to_numpy(), pb["primary_action"].to_numpy()
    rel = [relation(*x) for x in zip(ia, ib, da, db, ca, cb)]
    same_act = np.where((aa != "") & (ab != ""), (aa == ab).astype(np.float32), np.nan).astype(np.float32)
    ha, hb = pa["high_alert"].to_numpy(), pb["high_alert"].to_numpy()
    return {
        "label_relation": np.asarray(rel, dtype=object),
        "label_ingredient_jaccard": np.asarray([_jaccard(x, y) for x, y in zip(ia, ib)], dtype=np.float32),
        "label_same_action_class": same_act,
        "label_high_alert_a": ha, "label_high_alert_b": hb,
        "label_either_high_alert": ((ha != "") | (hb != "")).astype(np.uint8),
        "label_any_high_alert": (pa["any_high_alert"].to_numpy().astype(bool)
                                 | pb["any_high_alert"].to_numpy().astype(bool)).astype(np.uint8),
    }
