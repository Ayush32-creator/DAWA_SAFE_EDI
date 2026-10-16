"""Candidate pair generation (blocking) at the brand-stem level.

Comparing all ~123k stems with each other would be ~7.6 billion pairs, so we
keep only pairs proposed by at least one cheap "blocker":

1. tfidf     character 2-3-gram TF-IDF (char_wb, so word edges count); top-K
             cosine neighbours of every stem (CLAUDE.md).
2. lev, jw, jw_rev
             nearest-neighbour blocking on whole-string similarity: every stem
             keeps its top-K most similar stems in the whole catalogue by
             normalised Levenshtein, Jaro-Winkler, and Jaro-Winkler on the
             reversed strings (shared endings: Trajenta/Admenta, Levolin/Duolin).
             Top-K adapts to crowded regions (many "ol..." stems), which fixed
             thresholds and prefix rules do not. Added in Phase 2 after the first
             run (tfidf + phonetic + prefix) reached only 63% recall.
3. phonetic  every pair of stems with the same Metaphone code (letters only).
             (jellyfish has no Double Metaphone; Metaphone is used.)
4. prefix    same first 3 letters; inside each group every stem keeps its
             top-M stems by Jaro-Winkler (groups are up to ~1,700 stems).
5. extension same stem, different variant (Pan vs Pan-D).

Memory: every blocker returns sorted unique int64 pair keys (a * n + b with
a < b); the union and the per-blocker flags use NumPy set operations, and all
similarity matrices are computed in row chunks (~100 MB each).
"""
from __future__ import annotations

import jellyfish
import numpy as np
import pandas as pd
from rapidfuzz.distance import JaroWinkler, Levenshtein
from rapidfuzz.process import cdist
from sklearn.feature_extraction.text import TfidfVectorizer

TFIDF_K = 25          # neighbours per stem (CLAUDE.md: top 20-30)
TFIDF_NGRAMS = (2, 3)
TFIDF_CHUNK = 128     # rows per chunk; 128 x 123k float32 = ~63 MB dense
KNN_K = 50            # neighbours per stem for each string scorer (fixed from the compute budget)
KNN_CHUNK = 200       # rows per chunk; 200 x 123k float32 = ~99 MB
PREFIX_LEN = 3
PREFIX_TOP_M = 10     # Jaro-Winkler neighbours kept per stem inside a prefix group

KNN_SCORERS = {
    "lev": (Levenshtein.normalized_similarity, False),
    "jw": (JaroWinkler.normalized_similarity, False),
    "jw_rev": (JaroWinkler.normalized_similarity, True),
}
BLOCKERS = ["tfidf", "lev", "jw", "jw_rev", "phonetic", "prefix"]


# ---------------------------------------------------------------- pair keys

def to_keys(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    """Encode undirected pairs as sorted unique int64 keys (self-pairs dropped)."""
    a, b = np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    keep = lo != hi
    return np.unique(lo[keep] * n + hi[keep])


def from_keys(keys: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Decode int64 keys back to (a, b) int32 row ids."""
    return (keys // n).astype(np.int32), (keys % n).astype(np.int32)


def _topk_rows(sim: np.ndarray, k: int, start: int) -> tuple[np.ndarray, np.ndarray]:
    """Top-k columns per row of a chunk similarity matrix (self excluded, sim > 0)."""
    rows = np.arange(sim.shape[0])
    sim[rows, rows + start] = -1.0
    k = min(k, sim.shape[1] - 1)
    idx = np.argpartition(-sim, k - 1, axis=1)[:, :k]
    val = np.take_along_axis(sim, idx, axis=1)
    src = np.repeat(np.arange(start, start + sim.shape[0]), k).reshape(-1, k)
    keep = val > 0
    return src[keep], idx[keep]


# ---------------------------------------------------------------- blockers

def tfidf_matrix(stems: pd.Series):
    """Fit the character n-gram TF-IDF on the stems; rows are L2-normalised (cosine = dot)."""
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=TFIDF_NGRAMS, dtype=np.float32,
                          sublinear_tf=True)
    return vec.fit_transform(stems.astype(str))


def tfidf_keys(X, k: int = TFIDF_K, chunk: int = TFIDF_CHUNK) -> np.ndarray:
    """Top-k cosine neighbours of every row of X, as pair keys."""
    n = X.shape[0]
    XT = X.T.tocsr()
    srcs, dsts = [], []
    for start in range(0, n, chunk):
        sim = (X[start:start + chunk] @ XT).toarray()
        s, d = _topk_rows(sim, k, start)
        srcs.append(s)
        dsts.append(d)
    return to_keys(np.concatenate(srcs), np.concatenate(dsts), n)


def knn_keys(stems: list[str], scorer, reverse: bool = False, k: int = KNN_K,
             chunk: int = KNN_CHUNK) -> np.ndarray:
    """Top-k neighbours of every stem in the whole list by a rapidfuzz similarity scorer."""
    names = [s[::-1] for s in stems] if reverse else list(stems)
    n = len(names)
    srcs, dsts = [], []
    for start in range(0, n, chunk):
        sim = cdist(names[start:start + chunk], names, scorer=scorer, dtype=np.float32, workers=-1)
        s, d = _topk_rows(sim, k, start)
        srcs.append(s)
        dsts.append(d)
    return to_keys(np.concatenate(srcs), np.concatenate(dsts), n)


def metaphone_codes(stems: pd.Series) -> pd.Series:
    """Metaphone code of each stem, computed on its letters only ('' if none)."""
    letters = stems.astype(str).str.replace(r"[^a-z]", "", regex=True)
    return letters.map(lambda s: jellyfish.metaphone(s) if s else "")


def phonetic_keys(stems: pd.Series) -> np.ndarray:
    """All pairs of stems with the same non-empty Metaphone code."""
    codes = metaphone_codes(stems).to_numpy()
    n = len(codes)
    order = np.argsort(codes, kind="stable")
    sc = codes[order]
    srcs, dsts = [], []
    bounds = np.flatnonzero(np.r_[True, sc[1:] != sc[:-1], True])
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        if hi - lo < 2 or sc[lo] == "":
            continue
        v = order[lo:hi]
        i, j = np.triu_indices(len(v), k=1)
        srcs.append(v[i])
        dsts.append(v[j])
    if not srcs:
        return np.array([], dtype=np.int64)
    return to_keys(np.concatenate(srcs), np.concatenate(dsts), n)


def prefix_keys(stems: pd.Series, prefix_len: int = PREFIX_LEN, top_m: int = PREFIX_TOP_M) -> np.ndarray:
    """Within each same-prefix group, each stem's top-M neighbours by Jaro-Winkler similarity."""
    s = stems.astype(str)
    n = len(s)
    df = pd.DataFrame({"p": s.str[:prefix_len].values, "stem": s.values, "id": np.arange(n)})
    df = df[df["p"].str.len() == prefix_len]
    srcs, dsts = [], []
    for _, g in df.groupby("p", sort=False):
        if len(g) < 2:
            continue
        ids = g["id"].to_numpy()
        sim = cdist(g["stem"].tolist(), g["stem"].tolist(),
                    scorer=JaroWinkler.normalized_similarity, dtype=np.float32)
        np.fill_diagonal(sim, -1.0)
        m = min(top_m, len(g) - 1)
        nn = np.argpartition(-sim, m - 1, axis=1)[:, :m]
        srcs.append(np.repeat(ids, m))
        dsts.append(ids[nn.ravel()])
    return to_keys(np.concatenate(srcs), np.concatenate(dsts), n)


def pair_cosine(X, a: np.ndarray, b: np.ndarray, chunk: int = 200_000) -> np.ndarray:
    """Cosine (dot of L2-normalised rows) for given row pairs, in chunks."""
    out = np.empty(len(a), dtype=np.float32)
    for s in range(0, len(a), chunk):
        e = min(s + chunk, len(a))
        out[s:e] = np.asarray(X[a[s:e]].multiply(X[b[s:e]]).sum(axis=1)).ravel()
    return out


def cross_stem_candidates(stems: pd.Series, log=print) -> dict:
    """Run all cross-stem blockers.

    Returns {'keys': sorted int64 union keys, 'n': number of stems,
    'flags': {blocker: bool array aligned with keys}, 'tfidf_cos': float32 array}.
    """
    stems = stems.astype(str).reset_index(drop=True)
    n = len(stems)
    names = stems.tolist()
    X = tfidf_matrix(stems)
    keys_by = {"tfidf": tfidf_keys(X)}
    log(f"  tfidf: {len(keys_by['tfidf']):,}")
    for name, (scorer, rev) in KNN_SCORERS.items():
        keys_by[name] = knn_keys(names, scorer, reverse=rev)
        log(f"  {name}: {len(keys_by[name]):,}")
    keys_by["phonetic"] = phonetic_keys(stems)
    keys_by["prefix"] = prefix_keys(stems)
    log(f"  phonetic: {len(keys_by['phonetic']):,}  prefix: {len(keys_by['prefix']):,}")
    union = np.unique(np.concatenate([keys_by[b] for b in BLOCKERS]))
    flags = {b: np.isin(union, keys_by[b], assume_unique=True) for b in BLOCKERS}
    del keys_by
    a, b = from_keys(union, n)
    return {"keys": union, "n": n, "flags": flags, "tfidf_cos": pair_cosine(X, a, b)}


def extension_pairs(units: pd.DataFrame) -> pd.DataFrame:
    """Same stem, different variant. ``units`` has columns stem, variant.

    Returns stem, variant_a, variant_b with variant_a < variant_b.
    """
    u = units[["stem", "variant"]].astype(str).drop_duplicates().sort_values(["stem", "variant"])
    stems_arr, var_arr = u["stem"].to_numpy(), u["variant"].to_numpy()
    bounds = np.flatnonzero(np.r_[True, stems_arr[1:] != stems_arr[:-1], True])
    sa, va, vb = [], [], []
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        if hi - lo < 2:
            continue
        i, j = np.triu_indices(hi - lo, k=1)
        sa.append(np.repeat(stems_arr[lo], len(i)))
        va.append(var_arr[lo:hi][i])
        vb.append(var_arr[lo:hi][j])
    return pd.DataFrame({"stem": np.concatenate(sa), "variant_a": np.concatenate(va),
                         "variant_b": np.concatenate(vb)})
