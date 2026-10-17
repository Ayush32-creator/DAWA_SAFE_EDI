"""Training pairs for the confusability model (Phase 4, team decisions 2026-10-18).

Positives
    ISMP confused-name pairs, minus the 11 pairs that share a name once
    bracketed notes are removed (``same_name_after_clean``) and any pair whose
    two names reduce to the same unit.
Negatives (NEG_PER_POSITIVE x positives of each type)
    ismp_random    random pairs of ISMP names not listed as confused
    ismp_hard      each ISMP name's nearest ISMP names (Levenshtein, top
                   ISMP_HARD_K) that are not listed as confused
    indian_random  random pairs of A-Z brand stems
    indian_hard    uniform sample of Phase 2 blocking candidates (similar-looking
                   by construction) - "similar but not known to be confused"
    The ISMP-name negatives stop the model from learning "US/ISMP-style names =
    positive, Indian names = negative".
Exclusions
    Every Indian test pair (161, both orders; units from the published brand
    names and from the matched Kaggle names) is removed from every set.
    Negatives that involve any stem of a test brand are also removed, so the
    test brands' distractors (Phase 4 evaluation) never appear in training.
Label noise
    Hard negatives are "not known to be confused", not "known safe": some may
    be confusable. Reported as a limitation.
Groups (for grouped cross-validation)
    Connected components of the ISMP positive-pair graph, so a drug name
    never sits in both a training and a validation fold of positives.
    ISMP negatives join the component of their first name; Indian negatives
    get their own groups.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cdist

from dawasafe.models.pairdata import unit_features, unit_of, unordered_key

SEED = 42
NEG_PER_POSITIVE = 1      # negatives of each of the four types per positive
ISMP_HARD_K = 5           # nearest ISMP names per name for the hard-negative pool
NEG_TYPES = ["ismp_random", "ismp_hard", "indian_random", "indian_hard"]


def test_exclusions(test: pd.DataFrame) -> tuple[set, set]:
    """(unordered unit-pair keys, stems) of the Indian test pairs, from published and Kaggle names."""
    keys, stems = set(), set()
    for r in test.to_dict("records"):
        variants = []
        for s in "ab":
            names = [r[f"brand_{s}"]]
            kn = r.get(f"kaggle_name_{s}")
            if isinstance(kn, str) and kn.strip():
                names.append(kn)
            us = [unit_of(n) for n in names]
            variants.append(us)
            stems.update(u[0] for u in us)
        for ua in variants[0]:
            for ub in variants[1]:
                keys.add(unordered_key(*ua, *ub))
                keys.add(("stems",) + tuple(sorted((ua[0], ub[0]))))
    return keys, stems


def _excluded(sa, va, sb, vb, keys) -> bool:
    return unordered_key(sa, va, sb, vb) in keys or ("stems",) + tuple(sorted((sa, sb))) in keys


class _UnionFind:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def build_training_pairs(ismp: pd.DataFrame, stems: list[str], candidates: pd.DataFrame,
                         test: pd.DataFrame, seed: int = SEED) -> tuple[pd.DataFrame, dict]:
    """Return (pairs with units, label, pair_source, group and features; counts for the report).

    ``candidates`` has stem_id_a, stem_id_b, variant_a, variant_b (Phase 2 candidate pairs).
    """
    rng = np.random.default_rng(seed)
    test_keys, test_stems = test_exclusions(test)
    counts = {"ismp_pairs": len(ismp)}

    # ---- positives
    pos = ismp[~ismp["same_name_after_clean"].astype(bool)].copy()
    counts["dropped_same_name"] = len(ismp) - len(pos)
    ua = [unit_of(n) for n in pos["name_a"]]
    ub = [unit_of(n) for n in pos["name_b"]]
    pos = pd.DataFrame({"name_a": pos["name_a"].values, "name_b": pos["name_b"].values,
                        "stem_a": [u[0] for u in ua], "variant_a": [u[1] for u in ua],
                        "stem_b": [u[0] for u in ub], "variant_b": [u[1] for u in ub]})
    same_unit = (pos.stem_a == pos.stem_b) & (pos.variant_a == pos.variant_b)
    counts["dropped_same_unit"] = int(same_unit.sum())
    pos = pos[~same_unit]
    in_test = [_excluded(*r, test_keys) for r in pos[["stem_a", "variant_a", "stem_b", "variant_b"]].values]
    counts["dropped_positive_in_test"] = int(np.sum(in_test))
    pos = pos[~np.asarray(in_test, dtype=bool)].reset_index(drop=True)
    pos["pair_source"] = "ismp_positive"
    n_pos = len(pos)
    n_neg = NEG_PER_POSITIVE * n_pos

    # ---- ISMP vocabulary
    vocab = sorted(set(ismp["name_a"]) | set(ismp["name_b"]))
    vunit = {n: unit_of(n) for n in vocab}
    listed = {unordered_key(*vunit[a], *vunit[b]) for a, b in zip(ismp["name_a"], ismp["name_b"])}
    listed |= {tuple(sorted((a, b))) for a, b in zip(ismp["name_a"], ismp["name_b"])}

    def ismp_ok(a, b):
        ua_, ub_ = vunit[a], vunit[b]
        return (a != b and ua_ != ub_ and tuple(sorted((a, b))) not in listed
                and unordered_key(*ua_, *ub_) not in listed
                and ua_[0] not in test_stems and ub_[0] not in test_stems)

    def take(pool, n, label):
        pool = list(dict.fromkeys(pool))
        if len(pool) < n:
            raise ValueError(f"only {len(pool)} candidates for {label}, need {n}")
        sel = rng.choice(len(pool), size=n, replace=False)
        return [pool[i] for i in sorted(sel)]

    # random ISMP pairs (oversample, filter, then take n)
    vi = rng.integers(0, len(vocab), size=(n_neg * 20, 2))
    pool = [tuple(sorted((vocab[i], vocab[j]))) for i, j in vi if ismp_ok(vocab[i], vocab[j])]
    ismp_random = take(pool, n_neg, "ismp_random")
    # hard ISMP pairs: nearest neighbours by Levenshtein inside the vocabulary
    sim = cdist(vocab, vocab, scorer=Levenshtein.normalized_similarity, dtype=np.float32, workers=-1)
    np.fill_diagonal(sim, -1)
    nn = np.argsort(-sim, axis=1)[:, :ISMP_HARD_K * 3]
    pool = []
    for i, row in enumerate(nn):
        kept = [j for j in row if ismp_ok(vocab[i], vocab[j])][:ISMP_HARD_K]
        pool += [tuple(sorted((vocab[i], vocab[j]))) for j in kept]
    counts["ismp_hard_pool"] = len(set(pool))
    ismp_hard = take(pool, n_neg, "ismp_hard")

    def ismp_frame(pairs, source):
        return pd.DataFrame({"name_a": [a for a, _ in pairs], "name_b": [b for _, b in pairs],
                             "stem_a": [vunit[a][0] for a, _ in pairs], "variant_a": [vunit[a][1] for a, _ in pairs],
                             "stem_b": [vunit[b][0] for _, b in pairs], "variant_b": [vunit[b][1] for _, b in pairs],
                             "pair_source": source})

    # ---- Indian negatives
    stems = np.asarray(stems, dtype=object)
    bad = np.isin(stems, list(test_stems))
    si = rng.integers(0, len(stems), size=(n_neg * 3, 2))
    si = si[(si[:, 0] != si[:, 1]) & ~bad[si[:, 0]] & ~bad[si[:, 1]]]
    si = np.unique(np.sort(si, axis=1), axis=0)
    si = si[rng.choice(len(si), size=n_neg, replace=False)]
    indian_random = pd.DataFrame({"stem_a": stems[si[:, 0]], "variant_a": "", "stem_b": stems[si[:, 1]],
                                  "variant_b": "", "pair_source": "indian_random"})
    c = candidates[~bad[candidates.stem_id_a.to_numpy()] & ~bad[candidates.stem_id_b.to_numpy()]]
    c = c.iloc[np.sort(rng.choice(len(c), size=n_neg, replace=False))]
    indian_hard = pd.DataFrame({"stem_a": stems[c.stem_id_a.to_numpy()], "variant_a": c.variant_a.astype(str).values,
                                "stem_b": stems[c.stem_id_b.to_numpy()], "variant_b": c.variant_b.astype(str).values,
                                "pair_source": "indian_hard"})
    for d in (indian_random, indian_hard):
        d["name_a"] = (d.stem_a + " " + d.variant_a).str.strip()
        d["name_b"] = (d.stem_b + " " + d.variant_b).str.strip()

    pairs = pd.concat([pos, ismp_frame(ismp_random, "ismp_random"), ismp_frame(ismp_hard, "ismp_hard"),
                       indian_random, indian_hard], ignore_index=True)
    pairs["label"] = (pairs["pair_source"] == "ismp_positive").astype(np.int8)
    # safety: nothing from the test set (both orders) may remain
    assert not any(_excluded(*r, test_keys) for r in pairs[["stem_a", "variant_a", "stem_b", "variant_b"]].values)

    # ---- groups
    uf = _UnionFind()
    for a, b in zip(pos["name_a"], pos["name_b"]):
        uf.union(("ismp", a), ("ismp", b))
    groups = []
    for r in pairs.itertuples(index=False):
        if r.pair_source.startswith("ismp"):
            groups.append(str(uf.find(("ismp", r.name_a))))
        else:
            groups.append(f"indian_{len(groups)}")
    codes, _ = pd.factorize(pd.Series(groups))
    pairs["group"] = codes

    feats = unit_features(pairs.stem_a, pairs.variant_a, pairs.stem_b, pairs.variant_b)
    pairs = pd.concat([pairs.reset_index(drop=True), feats], axis=1)
    counts.update({"positives": n_pos, **{t: int((pairs.pair_source == t).sum()) for t in NEG_TYPES},
                   "groups": int(pairs.group.nunique()), "test_stems_excluded": len(test_stems)})
    return pairs, counts
