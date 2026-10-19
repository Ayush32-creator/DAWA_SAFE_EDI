"""Regulator mode: screen a *proposed* brand name against existing Indian brands (Phase 7).

Like the FDA's name screening (POCA), but with the DawaSafe model:
1. The proposed name is parsed to a stem (``unit_of``); if that stem already exists in the
   catalogue, this is reported first (identical names cannot be judged by similarity).
2. Candidate existing brands come from the Phase 2 blockers (``CandidateIndex``), so the
   same pairs the market audit considered are considered here.
3. Each candidate is scored by the frozen Phase 4 audit scorer (confusability 0-1) and
   explained in plain English (``dawasafe.models.explain``).
4. If the applicant gives the intended ingredients (and optionally the class), every
   candidate gets the same danger level and tier as in the audit (``config/danger.json``):
   same ingredients < same class < different class < high-alert drug involved. Ingredients are
   compared as base ingredients (salt/ester words dropped: olmesartan medoxomil = olmesartan),
   and doses are not compared, so identical sets count as "same composition". Without ingredients,
   the tier is not computed and the existing brand's own high-alert status is shown.

Decision support for screening only; the final judgement stays with the regulator.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from dawasafe.data.normalize import base_ingredient, normalize_ingredient
from dawasafe.features.labels import relation
from dawasafe.models.explain import contributions_and_reasons
from dawasafe.models.pairdata import unit_features, unit_of
from dawasafe.risk.danger import danger_levels, tiers


def parse_ingredients(text: str) -> str:
    """'Olmesartan Medoxomil + Amlodipine' / 'olmesartan, amlodipine' -> sorted 'a + b' key (A-Z format)."""
    parts = [normalize_ingredient(p) for p in re.split(r"[+,;/&]| and ", str(text or "")) if p.strip()]
    return " + ".join(sorted(set(filter(None, parts))))


def base_key(ingredients: str) -> str:
    """Sorted base-ingredient key of an 'a + b' string (salt/ester words dropped)."""
    return " + ".join(sorted({base_ingredient(p.strip()) for p in str(ingredients or "").split(" + ") if p.strip()}))


class NameScreener:
    """Everything regulator mode needs, built once (the app caches it)."""

    def __init__(self, candidate_index, info: pd.DataFrame, profiles: pd.DataFrame, model, features: list[str],
                 threshold: float, danger_cfg: dict):
        self.ci = candidate_index
        self.stems = candidate_index.names
        self.info = info.set_index("stem")
        self.prof = profiles.set_index("stem")
        self.model, self.features, self.threshold, self.cfg = model, features, threshold, danger_cfg
        ha = self.prof[self.prof.high_alert.fillna("") != ""]
        self.high_alert_by_ingredients = dict(zip(map(base_key, ha.primary_ingredients), ha.high_alert))

    def screen(self, name: str, ingredients: str = "", drug_class: str = "", top: int = 20) -> dict:
        """Ranked existing brands that ``name`` could be confused with.

        Returns {'stem', 'exists': bool, 'existing': dict | None, 'intended': str, 'table': DataFrame}.
        """
        stem, _ = unit_of(name)
        exists = stem in self.info.index
        cand = [self.stems[i] for i in self.ci.candidates([stem])[0] if self.stems[i] != stem]
        out = {"stem": stem, "exists": exists, "intended": parse_ingredients(ingredients),
               "existing": self.info.loc[stem].to_dict() if exists else None}
        if not cand:
            out["table"] = pd.DataFrame()
            return out
        X = unit_features([stem] * len(cand), [""] * len(cand), cand, [""] * len(cand))[self.features]
        p = self.model.predict_proba(X)[:, 1]
        order = np.argsort(-p)[:top]
        cand = [cand[i] for i in order]
        X, p = X.iloc[order].reset_index(drop=True), p[order]
        pr = self.prof.reindex(cand)
        t = pd.DataFrame({
            "existing_brand": [self.info.at[c, "display"] if c in self.info.index else c.title() for c in cand],
            "composition": pr.primary_ingredients.fillna("").to_numpy(),
            "therapeutic_class": pr.primary_class.fillna("").to_numpy(),
            "existing_high_alert": pr.high_alert.fillna("").to_numpy(),
            "confusability": p.round(3), "confusable": p >= self.threshold})
        t["why_similar"] = [" ".join(r) for r in
                            contributions_and_reasons(self.model, X, [stem] * len(cand), cand)]
        ing = out["intended"]
        if ing:
            ib = base_key(ing)
            rel = np.array([relation(ib, base_key(ci), "", "", drug_class.upper().strip(), cc)
                            for ci, cc in zip(t.composition, t.therapeutic_class)], dtype=object)
            own_ha = self.high_alert_by_ingredients.get(ib, "")
            either = (t.existing_high_alert != "").to_numpy() | bool(own_ha)
            danger = danger_levels(rel, either, self.cfg)
            t["relation"] = rel
            t["tier"] = tiers(p, self.threshold, danger, self.cfg)
            t["risk"] = (p * danger).round(3)
            out["intended_high_alert"] = own_ha
        out["table"] = t
        return out
