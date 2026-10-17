"""Catalogue candidates for arbitrary query names (evaluation, regulator mode).

For a query stem that need not be in the catalogue, return the catalogue
stems the Phase 2 blockers would propose for it, with the same settings
(blocking.py): top-K by Levenshtein, Jaro-Winkler and reversed Jaro-Winkler,
top TFIDF_K by character n-gram cosine, every stem with the same Metaphone
code, and the top PREFIX_TOP_M stems by Jaro-Winkler among stems with the
same first PREFIX_LEN letters.

This is how the Indian test brands get their distractor lists in Phase 4: the
ranking metrics therefore do not depend on whether blocking recalled the pair
(the true partner is always added to the list).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from rapidfuzz.distance import JaroWinkler
from rapidfuzz.process import cdist
from sklearn.feature_extraction.text import TfidfVectorizer

from dawasafe.pairs.blocking import (KNN_K, KNN_SCORERS, PREFIX_LEN, PREFIX_TOP_M, TFIDF_K, TFIDF_NGRAMS,
                                     metaphone_codes)

QUERY_CHUNK = 64


class CandidateIndex:
    """Blocker structures over a fixed stem list, queried by arbitrary strings."""

    def __init__(self, stems):
        self.stems = pd.Series([str(s) for s in stems])
        self.names = self.stems.tolist()
        self.rev = [s[::-1] for s in self.names]
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=TFIDF_NGRAMS, dtype=np.float32,
                                   sublinear_tf=True)
        self.X = self.vec.fit_transform(self.stems)
        self.XT = self.X.T.tocsr()
        self.codes = metaphone_codes(self.stems).to_numpy()
        self.by_code = pd.Series(np.arange(len(self.codes))).groupby(self.codes).apply(np.asarray).to_dict()
        self.prefix = self.stems.str[:PREFIX_LEN].to_numpy()
        self.by_prefix = pd.Series(np.arange(len(self.prefix))).groupby(self.prefix).apply(np.asarray).to_dict()

    @staticmethod
    def _top(sim: np.ndarray, k: int) -> list[np.ndarray]:
        k = min(k, sim.shape[1])
        idx = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        return [row[sim[i, row] > 0] for i, row in enumerate(idx)]

    def candidates(self, queries: list[str]) -> list[np.ndarray]:
        """Sorted unique catalogue row ids proposed for each query string."""
        queries = [str(q) for q in queries]
        out = [[] for _ in queries]
        for s in range(0, len(queries), QUERY_CHUNK):
            chunk = queries[s:s + QUERY_CHUNK]
            for scorer, rev in KNN_SCORERS.values():
                q = [x[::-1] for x in chunk] if rev else chunk
                sim = cdist(q, self.rev if rev else self.names, scorer=scorer, dtype=np.float32, workers=-1)
                for i, ids in enumerate(self._top(sim, KNN_K)):
                    out[s + i].append(ids)
            sim = (self.vec.transform(chunk) @ self.XT).toarray()
            for i, ids in enumerate(self._top(sim, TFIDF_K)):
                out[s + i].append(ids)
        qcodes = metaphone_codes(pd.Series(queries)).to_numpy()
        for i, q in enumerate(queries):
            if qcodes[i] and qcodes[i] in self.by_code:
                out[i].append(self.by_code[qcodes[i]])
            group = self.by_prefix.get(q[:PREFIX_LEN]) if len(q) >= PREFIX_LEN else None
            if group is not None and len(group):
                sim = cdist([q], [self.names[j] for j in group], scorer=JaroWinkler.normalized_similarity,
                            dtype=np.float32)[0]
                m = min(PREFIX_TOP_M, len(group))
                out[i].append(group[np.argpartition(-sim, m - 1)[:m]])
        return [np.unique(np.concatenate(o)) if o else np.array([], dtype=np.int64) for o in out]
