"""Pairwise similarity features for candidate stem pairs (Phase 3).

Feature groups (CLAUDE.md, Phase 3); all similarities are in [0, 1]:

A. spelling (look-alike)
    lev        normalised Levenshtein similarity
    dl         normalised Damerau-Levenshtein similarity (transpositions cost 1)
    jw         Jaro-Winkler similarity
    lcs        normalised longest-common-subsequence similarity
    dice2      bigram Dice coefficient       2|A∩B| / (|A|+|B|)
    dice3      trigram Dice coefficient
    prefix     length of the common prefix (characters)
    suffix     length of the common suffix (characters)
    len_diff   absolute length difference (characters)
B. sound (sound-alike), on letters only
    soundex_eq, metaphone_eq, nysiis_eq   1 if the codes are equal (and non-empty)
    metaphone_sim, nysiis_sim             normalised Levenshtein similarity of the codes
C. Indian accent: groups A and B again on indian_normalize()d strings,
   prefixed "ind_" (the RQ3 ablation drops all ind_* columns)
D. handwriting
    hw         handwriting look-alike similarity (handwriting.py)

All per-stem work (codes, normalisation, n-gram sets, encodings) is done once
in a StringSpace; a chunk of pairs is then just two arrays of stem ids, and
every feature is computed with vectorised C/numba code.
"""
from __future__ import annotations

import jellyfish
import numpy as np
from rapidfuzz.distance import DamerauLevenshtein, JaroWinkler, LCSseq, Levenshtein, Postfix, Prefix
from rapidfuzz.process import cpdist
from sklearn.feature_extraction.text import CountVectorizer

from dawasafe.features.handwriting import encode, hw_similarity_ids
from dawasafe.features.indian import indian_normalize

SPELLING = ["lev", "dl", "jw", "lcs", "dice2", "dice3", "prefix", "suffix", "len_diff"]
SOUND = ["soundex_eq", "metaphone_eq", "nysiis_eq", "metaphone_sim", "nysiis_sim"]
INDIAN = [f"ind_{f}" for f in SPELLING + SOUND]
HANDWRITING = ["hw"]
VARIANT = ["same_stem", "variant_differs", "suffix_extension"]
FEATURES = SPELLING + SOUND + INDIAN + HANDWRITING + VARIANT

_SCORERS = {"lev": Levenshtein.normalized_similarity, "dl": DamerauLevenshtein.normalized_similarity,
            "jw": JaroWinkler.normalized_similarity, "lcs": LCSseq.normalized_similarity}


def _letters(s: str) -> str:
    return "".join(ch for ch in s if "a" <= ch <= "z")


def _code(fn, s: str) -> str:
    s = _letters(s)
    return fn(s) if s else ""


class StringSpace:
    """Per-stem precomputation for one string representation (raw or Indian-normalised)."""

    def __init__(self, strings, with_handwriting: bool = False):
        self.s = np.asarray([str(x) for x in strings], dtype=object)
        self.length = np.fromiter((len(x) for x in self.s), dtype=np.int16, count=len(self.s))
        self.soundex = np.asarray([_code(jellyfish.soundex, x) for x in self.s], dtype=object)
        self.metaphone = np.asarray([_code(jellyfish.metaphone, x) for x in self.s], dtype=object)
        self.nysiis = np.asarray([_code(jellyfish.nysiis, x) for x in self.s], dtype=object)
        self.grams = {}
        for n in (2, 3):
            vec = CountVectorizer(analyzer="char", ngram_range=(n, n), binary=True, dtype=np.float32)
            # strings shorter than n have no n-grams; give them an empty row
            m = vec.fit_transform(self.s.tolist())
            self.grams[n] = (m.tocsr(), np.asarray(m.sum(axis=1)).ravel().astype(np.float32))
        self.hw = encode(self.s.tolist()) if with_handwriting else None

    def _dice(self, n: int, ia: np.ndarray, ib: np.ndarray) -> np.ndarray:
        m, sizes = self.grams[n]
        inter = np.asarray(m[ia].multiply(m[ib]).sum(axis=1)).ravel()
        denom = sizes[ia] + sizes[ib]
        with np.errstate(invalid="ignore", divide="ignore"):
            d = np.where(denom > 0, 2.0 * inter / denom, 0.0)
        # two identical strings too short for n-grams are a perfect match
        same = (denom == 0) & (self.s[ia] == self.s[ib])
        d[same] = 1.0
        return d.astype(np.float32)

    def features(self, ia: np.ndarray, ib: np.ndarray, prefix: str = "") -> dict[str, np.ndarray]:
        """Groups A and B for the pairs (ia[k], ib[k])."""
        a, b = self.s[ia].tolist(), self.s[ib].tolist()
        out = {f"{prefix}{k}": cpdist(a, b, scorer=sc, dtype=np.float32, workers=-1) for k, sc in _SCORERS.items()}
        out[f"{prefix}dice2"] = self._dice(2, ia, ib)
        out[f"{prefix}dice3"] = self._dice(3, ia, ib)
        out[f"{prefix}prefix"] = cpdist(a, b, scorer=Prefix.similarity, dtype=np.int32, workers=-1).astype(np.uint8)
        out[f"{prefix}suffix"] = cpdist(a, b, scorer=Postfix.similarity, dtype=np.int32, workers=-1).astype(np.uint8)
        out[f"{prefix}len_diff"] = np.abs(self.length[ia] - self.length[ib]).astype(np.uint8)
        for name, codes in (("soundex", self.soundex), ("metaphone", self.metaphone), ("nysiis", self.nysiis)):
            ca, cb = codes[ia], codes[ib]
            out[f"{prefix}{name}_eq"] = ((ca == cb) & (ca != "")).astype(np.uint8)
        for name, codes in (("metaphone", self.metaphone), ("nysiis", self.nysiis)):
            out[f"{prefix}{name}_sim"] = cpdist(codes[ia].tolist(), codes[ib].tolist(),
                                                scorer=Levenshtein.normalized_similarity,
                                                dtype=np.float32, workers=-1)
        return out


class FeatureBuilder:
    """Computes all feature groups for chunks of candidate pairs over a fixed stem list."""

    def __init__(self, stems):
        self.raw = StringSpace(stems, with_handwriting=True)
        self.ind = StringSpace([indian_normalize(s) for s in stems])

    def compute(self, ia, ib, variant_a=None, variant_b=None) -> dict[str, np.ndarray]:
        """All FEATURES for pairs of stem ids; variant_a/b are '' for cross-stem pairs."""
        ia, ib = np.asarray(ia, dtype=np.int64), np.asarray(ib, dtype=np.int64)
        out = self.raw.features(ia, ib)
        out.update(self.ind.features(ia, ib, prefix="ind_"))
        out["hw"] = hw_similarity_ids(*self.raw.hw, ia, ib)
        n = len(ia)
        va = np.asarray(variant_a if variant_a is not None else [""] * n, dtype=object)
        vb = np.asarray(variant_b if variant_b is not None else [""] * n, dtype=object)
        same_stem = ia == ib
        out["same_stem"] = same_stem.astype(np.uint8)
        out["variant_differs"] = (same_stem & (va != vb)).astype(np.uint8)
        # base brand vs extended brand (Pan vs Pan-D): exactly one side has no variant
        out["suffix_extension"] = (same_stem & ((va == "") ^ (vb == ""))).astype(np.uint8)
        return {k: out[k] for k in FEATURES}


def features_for_strings(a: list[str], b: list[str]) -> dict[str, np.ndarray]:
    """Convenience: features for arbitrary string pairs (tests, ISMP pairs, the app)."""
    uniq = sorted(set(a) | set(b))
    pos = {s: i for i, s in enumerate(uniq)}
    fb = FeatureBuilder(uniq)
    return fb.compute([pos[x] for x in a], [pos[x] for x in b])
