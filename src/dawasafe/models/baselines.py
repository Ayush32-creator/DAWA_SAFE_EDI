"""Classic single-measure baselines for RQ2 (no training).

Each baseline maps a feature table to a score where higher = more confusable.
The "FDA-style average" is an approximation of POCA's idea (combine an
orthographic and a phonetic score), not POCA itself: POCA uses the ALINE
phonetic aligner, which is not available here.
"""
from __future__ import annotations

import pandas as pd


def fda_style_average(f: pd.DataFrame) -> pd.Series:
    """0.5 x mean spelling similarity (lev, jw, dice2) + 0.5 x mean phonetic-code similarity."""
    spelling = f[["lev", "jw", "dice2"]].mean(axis=1)
    phonetic = f[["metaphone_sim", "nysiis_sim"]].mean(axis=1)
    return 0.5 * spelling + 0.5 * phonetic


BASELINES = {
    "Levenshtein": lambda f: f["lev"],
    "Jaro-Winkler": lambda f: f["jw"],
    "Soundex match": lambda f: f["soundex_eq"],
    "Metaphone match": lambda f: f["metaphone_eq"],
    "Metaphone code similarity": lambda f: f["metaphone_sim"],
    "FDA-style average": fda_style_average,
}


def baseline_scores(f: pd.DataFrame) -> pd.DataFrame:
    """One column per baseline."""
    return pd.DataFrame({name: fn(f).astype(float).to_numpy() for name, fn in BASELINES.items()}, index=f.index)
