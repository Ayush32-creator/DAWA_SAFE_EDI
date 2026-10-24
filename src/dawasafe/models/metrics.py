"""Evaluation metrics for confusability scores (Phase 4).

Ranking (main RQ2 results): every Indian test pair gives two queries (A -> B
and B -> A). The true partner is ranked among the query's candidate list;
ties count half (expected rank under random tie-breaking), so a binary score
such as Soundex equality is not rewarded for ties.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

K_VALUES = (1, 5, 10, 20)


def expected_rank(target_score: float, other_scores: np.ndarray) -> float:
    """1 + number of better candidates + half the number of tied ones."""
    other_scores = np.asarray(other_scores, dtype=np.float64)
    return 1.0 + float((other_scores > target_score).sum()) + 0.5 * float((other_scores == target_score).sum())


def ranking_metrics(ranks: np.ndarray, ks=K_VALUES) -> dict[str, float]:
    """MRR and Recall@K from expected ranks."""
    ranks = np.asarray(ranks, dtype=np.float64)
    out = {"MRR": float(np.mean(1.0 / ranks))}
    for k in ks:
        out[f"R@{k}"] = float(np.mean(ranks <= k))
    return out


def bootstrap_ci(values: np.ndarray, stat=np.mean, n: int = 2000, seed: int = 42) -> tuple[float, float]:
    """95% percentile bootstrap interval of ``stat`` over the rows of ``values``."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values)
    idx = rng.integers(0, len(values), size=(n, len(values)))
    stats = np.array([stat(values[i]) for i in idx])
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def cluster_bootstrap_ci(df: pd.DataFrame, cluster: str, stat, n: int = 2000, seed: int = 42) -> tuple[float, float]:
    """95% percentile bootstrap interval of ``stat(df)``, resampling whole clusters, not rows.

    Used for the real prescriptions: lines on one prescription are not independent, so
    prescriptions (``cluster = "rx_id"``) are drawn with replacement and all their lines are kept.
    ``stat`` receives the resampled lines, e.g. ``lambda d: d.correct.mean()``. Resamples where
    ``stat`` is undefined (NaN, e.g. a ratio with no denominator) are left out.
    """
    rng = np.random.default_rng(seed)
    # row positions of each cluster (sorted by cluster); a resample is one iloc, not a concat per draw
    groups = [np.asarray(ix) for _, ix in sorted(df.reset_index(drop=True).groupby(cluster).indices.items())]
    flat = df.reset_index(drop=True)
    stats = []
    for _ in range(n):
        pick = rng.integers(0, len(groups), size=len(groups))
        stats.append(stat(flat.iloc[np.concatenate([groups[i] for i in pick])].reset_index(drop=True)))
    return float(np.nanpercentile(stats, 2.5)), float(np.nanpercentile(stats, 97.5))


def fleiss_kappa(counts: np.ndarray) -> float:
    """Fleiss' kappa from an items x categories matrix of rating counts (same number of raters per item).

    >>> round(fleiss_kappa(np.array([[2, 0], [0, 2], [2, 0]])), 3)
    1.0
    """
    counts = np.asarray(counts, dtype=np.float64)
    n = counts.sum(axis=1)
    if len(counts) == 0 or not np.all(n == n[0]) or n[0] < 2:
        raise ValueError("every item needs the same number (>= 2) of ratings")
    r = n[0]
    p_j = counts.sum(axis=0) / counts.sum()
    p_i = ((counts ** 2).sum(axis=1) - r) / (r * (r - 1))
    p_bar, p_e = p_i.mean(), (p_j ** 2).sum()
    return float((p_bar - p_e) / (1 - p_e)) if p_e < 1 else 1.0


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n: int = 2000, seed: int = 42) -> dict[str, float]:
    """Mean difference a - b with a 95% interval and the share of resamples where a <= b."""
    rng = np.random.default_rng(seed)
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    means = d[idx].mean(axis=1)
    return {"diff": float(d.mean()), "ci_low": float(np.percentile(means, 2.5)),
            "ci_high": float(np.percentile(means, 97.5)), "p_le_0": float((means <= 0).mean())}


def classification_metrics(y: np.ndarray, score: np.ndarray, threshold: float | None = None) -> dict[str, float]:
    """ROC-AUC, PR-AUC (average precision) and, given a threshold, precision/recall/F1."""
    y = np.asarray(y).astype(int)
    out = {"ROC_AUC": float(roc_auc_score(y, score)), "PR_AUC": float(average_precision_score(y, score)),
           "positives": int(y.sum()), "negatives": int((1 - y).sum())}
    if threshold is not None:
        pred = (np.asarray(score) >= threshold).astype(int)
        out.update(threshold=float(threshold), precision=float(precision_score(y, pred, zero_division=0)),
                   recall=float(recall_score(y, pred, zero_division=0)),
                   F1=float(f1_score(y, pred, zero_division=0)))
    return out


def best_f1_threshold(y: np.ndarray, score: np.ndarray) -> float:
    """Threshold that maximises F1 (used on out-of-fold training predictions only)."""
    y = np.asarray(y).astype(int)
    s = np.asarray(score, dtype=np.float64)
    best_t, best_f = 0.5, -1.0
    for t in np.unique(np.round(s, 4)):
        p = s >= t
        tp = (p & (y == 1)).sum()
        if tp == 0:
            continue
        f = 2 * tp / (p.sum() + (y == 1).sum())
        if f > best_f:
            best_t, best_f = float(t), float(f)
    return best_t


def summarise(df: pd.DataFrame, by: str, rank_col: str = "rank") -> pd.DataFrame:
    """Ranking metrics per value of ``by`` (e.g. per scorer)."""
    return pd.DataFrame({k: ranking_metrics(g[rank_col].to_numpy()) | {"queries": len(g)}
                         for k, g in df.groupby(by, sort=False)}).T
