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


def make_model(kind: str):
    """A fresh, unfitted model ('lr' or 'lgbm')."""
    if kind == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(**LR_PARAMS, random_state=SEED))
    if kind == "lgbm":
        return lgb.LGBMClassifier(**LGBM_PARAMS)
    raise ValueError(kind)


def folds(y: np.ndarray, groups: np.ndarray, n: int = N_FOLDS, seed: int = SEED):
    """Grouped, stratified folds (a name component never spans train and validation)."""
    return list(StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, groups))


def oof_predict(kind: str, X: pd.DataFrame, y: np.ndarray, splits) -> np.ndarray:
    """Out-of-fold scores for every training row."""
    out = np.zeros(len(y), dtype=np.float64)
    for tr, va in splits:
        m = make_model(kind).fit(X.iloc[tr], y[tr])
        out[va] = m.predict_proba(X.iloc[va])[:, 1]
    return out
