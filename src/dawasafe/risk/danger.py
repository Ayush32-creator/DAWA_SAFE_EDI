"""Danger scoring and risk tiers (Phase 4, RQ4).

risk = confusability x danger. The danger weights, the high-alert rule and the
tier cut-offs live in ``config/danger.json`` (fixed in
results/rq2_revision_plan.md before the audit was run):

    same_composition                0.1  low
    same_ingredients_diff_dose      0.4  medium
    diff_ingredients_same_class     0.6  medium-high
    diff_ingredients_class_unknown  0.7  class unknown (team decision)
    different_class                 0.8  high
    either drug high-alert          1.0  highest (only when the compositions differ)

A pair is *confusable* when its calibrated confusability reaches the scorer's
threshold; confusable pairs take the tier of their danger level (Critical >= 1.0,
High >= 0.7, Moderate >= 0.35, else Low); non-confusable pairs are Low.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from dawasafe.utils import paths

CONFIG = paths.ROOT / "config" / "danger.json"
TIERS = ["Critical", "High", "Moderate", "Low"]


def load_config(path: Path = CONFIG) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def danger_levels(relation: np.ndarray, either_high_alert: np.ndarray, cfg: dict,
                  class_unknown: float | None = None) -> np.ndarray:
    """Danger weight per pair; ``class_unknown`` overrides that weight (sensitivity check)."""
    weights = dict(cfg["danger"])
    if class_unknown is not None:
        weights["diff_ingredients_class_unknown"] = class_unknown
    rel = np.asarray(relation, dtype=object)
    d = np.array([weights[r] for r in rel], dtype=np.float32)
    ha = np.asarray(either_high_alert).astype(bool) & (rel != "same_composition")
    d[ha] = cfg["high_alert_danger"]
    return d


def tiers(confusability: np.ndarray, threshold: float, danger: np.ndarray, cfg: dict) -> np.ndarray:
    """Tier name per pair (see module docstring)."""
    out = np.full(len(danger), "Low", dtype=object)
    conf = np.asarray(confusability) >= threshold
    for t in sorted(cfg["tiers"], key=lambda x: x["min_danger"]):
        out[conf & (danger >= t["min_danger"])] = t["tier"]
    return out
