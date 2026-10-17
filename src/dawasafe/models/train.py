"""Confusability models (Phase 4): Logistic Regression and LightGBM.

Hyperparameters are fixed in advance (not tuned on the Indian test set; no
tuning on the training folds either, to keep the comparison simple and
reproducible). Every model outputs a confusability score in [0, 1].

Model variants
    full        all 32 features
    no_indian   without the 14 ind_* features (RQ3 ablation)
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dawasafe.features.pairwise import FEATURES
from dawasafe.models.pairdata import NO_INDIAN_FEATURES

SEED = 42
N_FOLDS = 5
FEATURE_SETS = {"full": FEATURES, "no_indian": NO_INDIAN_FEATURES}
LGBM_PARAMS = dict(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=20,
                   subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                   random_state=SEED, n_jobs=2, verbose=-1)
LR_PARAMS = dict(C=1.0, max_iter=5000)


DECREASING = {"len_diff", "ind_len_diff"}
UNCONSTRAINED = {"same_stem", "variant_differs", "suffix_extension"}


def monotone_constraints(features: list[str]) -> list[int]:
    """LightGBM monotone constraints (revision plan, experiment A): +1 for similarities,
    -1 for length differences, 0 for the variant flags."""
    return [-1 if f in DECREASING else 0 if f in UNCONSTRAINED else 1 for f in features]


def make_model(kind: str, features: list[str] | None = None, monotone: bool = False):
    """A fresh, unfitted model ('lr' or 'lgbm'); ``monotone`` needs the feature order."""
    if kind == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(**LR_PARAMS, random_state=SEED))
    if kind == "lgbm":
        extra = {"monotone_constraints": monotone_constraints(features)} if monotone else {}
        return lgb.LGBMClassifier(**LGBM_PARAMS, **extra)
    raise ValueError(kind)


def folds(y: np.ndarray, groups: np.ndarray, n: int = N_FOLDS, seed: int = SEED):
    """Grouped, stratified folds (a name component never spans train and validation)."""
    return list(StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, groups))


def oof_predict(kind: str, X: pd.DataFrame, y: np.ndarray, splits, monotone: bool = False) -> np.ndarray:
    """Out-of-fold scores for every training row."""
    out = np.zeros(len(y), dtype=np.float64)
    for tr, va in splits:
        m = make_model(kind, list(X.columns), monotone).fit(X.iloc[tr], y[tr])
        out[va] = m.predict_proba(X.iloc[va])[:, 1]
    return out
