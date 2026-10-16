"""Tests for blocking and blocking recall on tiny inputs."""
import numpy as np
import pandas as pd

from dawasafe.pairs import blocking
from dawasafe.pairs.recall import blocking_recall

STEMS = pd.Series(sorted(["olvance", "oleanz", "olmat", "zincovit", "jincovit", "ciplar", "cilacar",
                          "ciplactin", "telma", "telmikind", "medzol", "trajenta", "admenta"]))
N = len(STEMS)
POS = {s: i for i, s in enumerate(STEMS)}


def _key(x, y):
    a, b = sorted((POS[x], POS[y]))
    return a * N + b


def test_keys_roundtrip_and_no_self_pairs():
    k = blocking.to_keys(np.array([3, 1, 2, 2]), np.array([1, 3, 2, 0]), 5)
    a, b = blocking.from_keys(k, 5)
    assert list(zip(a, b)) == [(0, 2), (1, 3)]


def test_tfidf_keys_find_lookalikes():
    X = blocking.tfidf_matrix(STEMS)
    keys = blocking.tfidf_keys(X, k=2, chunk=3)     # small chunk exercises the loop
    assert _key("zincovit", "jincovit") in set(keys)


def test_knn_reverse_catches_shared_endings():
    keys = blocking.knn_keys(STEMS.tolist(), blocking.KNN_SCORERS["jw_rev"][0], reverse=True, k=1, chunk=4)
    assert _key("trajenta", "admenta") in set(keys)


def test_phonetic_keys():
    s = pd.Series(["zincovit", "zinkovit", "telma"])
    assert list(blocking.phonetic_keys(s)) == [0 * 3 + 1]


def test_prefix_keys_same_prefix_only():
    a, b = blocking.from_keys(blocking.prefix_keys(STEMS, prefix_len=3, top_m=1), N)
    assert all(STEMS[i][:3] == STEMS[j][:3] for i, j in zip(a, b))


def test_extension_pairs():
    units = pd.DataFrame({"stem": ["pan", "pan", "pan", "telma"], "variant": ["", "d", "dsr", ""]})
    e = blocking.extension_pairs(units)
    assert set(zip(e.stem, e.variant_a, e.variant_b)) == {("pan", "", "d"), ("pan", "", "dsr"), ("pan", "d", "dsr")}


def test_cross_candidates_flags_align():
    c = blocking.cross_stem_candidates(STEMS, log=lambda m: None)
    assert set(c["flags"]) == set(blocking.BLOCKERS)
    any_flag = np.zeros(len(c["keys"]), dtype=bool)
    for f in c["flags"].values():
        assert len(f) == len(c["keys"])
        any_flag |= f
    assert any_flag.all() and np.all(np.diff(c["keys"]) > 0)
    assert _key("olvance", "oleanz") in set(c["keys"])


def test_blocking_recall():
    units = pd.DataFrame([
        {"pair_id": "1", "stem_a": "olvance", "variant_a": "", "stem_b": "oleanz", "variant_b": "", "evaluable": True},
        {"pair_id": "2", "stem_a": "pan", "variant_a": "", "stem_b": "pan", "variant_b": "d", "evaluable": True},
        {"pair_id": "3", "stem_a": "telma", "variant_a": "", "stem_b": "zincovit", "variant_b": "", "evaluable": True},
        {"pair_id": "4", "stem_a": "", "variant_a": "", "stem_b": "", "variant_b": "", "evaluable": False},
    ])
    keys = np.array([_key("olvance", "oleanz")])
    flags = {"tfidf": np.array([True]), "lev": np.array([False])}
    ext = pd.DataFrame({"stem": ["pan"], "variant_a": [""], "variant_b": ["d"]})
    r = blocking_recall(units, POS, keys, flags, ext).set_index("pair_id")
    assert r.loc["1", "recalled"] and r.loc["1", "by_tfidf"] and not r.loc["1", "by_lev"]
    assert r.loc["2", "recalled"] and r.loc["2", "pair_kind"] == "extension"
    assert not r.loc["3", "recalled"]
    assert pd.isna(r.loc["4", "recalled"])
