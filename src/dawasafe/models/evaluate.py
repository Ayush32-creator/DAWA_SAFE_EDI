"""Indian test-set evaluation (Phase 4): scoring the 161 pairs and ranking partners.

Every test pair is scored directly from its two published brand names
(independent of blocking and of whether the brands are in Kaggle).

Ranking queries
    Each pair gives two queries, A -> B and B -> A. The query's candidate list is
    - the catalogue stems the Phase 2 blockers propose for the query
      (pairs.query.CandidateIndex), as cross-stem candidates, and
    - the other catalogue variants of the query's own stem (brand extensions),
    plus the true partner, which is always added. Other known partners of the
    same query brand (it can appear in several test pairs) are removed from the
    list ("filtered" ranking), and so is the query brand itself.
    The distractors are hard negatives by construction: names a blocker found
    similar to the query.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from dawasafe.features.indian import indian_normalize
from dawasafe.models.pairdata import unit_of
from dawasafe.pairs.query import CandidateIndex


def test_units(test: pd.DataFrame) -> pd.DataFrame:
    """Units of the published brand names, plus the flags used for subsets."""
    t = test.copy()
    for s in "ab":
        u = [unit_of(n) for n in t[f"brand_{s}"]]
        t[f"stem_{s}"] = [x[0] for x in u]
        t[f"variant_{s}"] = [x[1] for x in u]
    t["indian_norm_changes"] = [(indian_normalize(a) != a) or (indian_normalize(b) != b)
                                for a, b in zip(t.stem_a, t.stem_b)]
    return t


def build_queries(t: pd.DataFrame, stems: list[str], units: pd.DataFrame,
                  index: CandidateIndex | None = None) -> pd.DataFrame:
    """One row per (query, candidate): query_id, pair_id, direction, query/candidate units, is_target.

    ``units`` lists the catalogue (stem, variant) units (for extension distractors).
    """
    index = index or CandidateIndex(stems)
    stems = np.asarray(stems, dtype=object)
    variants_of = units.groupby("stem")["variant"].apply(lambda v: sorted(set(map(str, v)))).to_dict()
    partners = defaultdict(set)
    for r in t.itertuples(index=False):
        partners[(r.stem_a, r.variant_a)].add((r.stem_b, r.variant_b))
        partners[(r.stem_b, r.variant_b)].add((r.stem_a, r.variant_a))

    queries = []
    for r in t.itertuples(index=False):
        queries.append((r.pair_id, "a->b", (r.stem_a, r.variant_a), (r.stem_b, r.variant_b)))
        queries.append((r.pair_id, "b->a", (r.stem_b, r.variant_b), (r.stem_a, r.variant_a)))
    cand_ids = index.candidates([q[2][0] for q in queries])

    rows = []
    for qid, ((pid, direction, q, target), ids) in enumerate(zip(queries, cand_ids)):
        known = partners[q] | {target}
        known_stems = {p[0] for p in known if p[0] != q[0]}
        seen = {target, q}
        rows.append((qid, pid, direction, *q, *target, True))
        for st in stems[ids]:
            u = (st, "")
            if st == q[0] or st in known_stems or u in seen:
                continue
            seen.add(u)
            rows.append((qid, pid, direction, *q, *u, False))
        for v in variants_of.get(q[0], []):
            u = (q[0], v)
            if u in seen or u in known:
                continue
            seen.add(u)
            rows.append((qid, pid, direction, *q, *u, False))
    return pd.DataFrame(rows, columns=["query_id", "pair_id", "direction", "stem_q", "variant_q",
                                       "stem_c", "variant_c", "is_target"])


def ranks(df: pd.DataFrame, score_cols: list[str]) -> pd.DataFrame:
    """Expected rank of the target in every query, for every score column (ties count half)."""
    out = []
    for qid, g in df.groupby("query_id", sort=True):
        tgt = g["is_target"].to_numpy()
        rec = {"query_id": qid, "pair_id": g["pair_id"].iloc[0], "direction": g["direction"].iloc[0],
               "list_size": len(g)}
        for c in score_cols:
            s = g[c].to_numpy(dtype=np.float64)
            ts = s[tgt][0]
            other = s[~tgt]
            rec[c] = 1.0 + float((other > ts).sum()) + 0.5 * float((other == ts).sum())
        out.append(rec)
    return pd.DataFrame(out)
