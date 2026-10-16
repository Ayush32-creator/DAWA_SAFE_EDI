"""Tests for Phase 3 features: Indian normaliser, handwriting distance, pairwise features."""
import numpy as np
import pytest

from dawasafe.features.handwriting import hw_similarity
from dawasafe.features.indian import RULES, indian_normalize
from dawasafe.features.pairwise import FEATURES, features_for_strings


@pytest.mark.parametrize("a, b", [
    ("zincovit", "jincovit"),      # z -> j
    ("phenergan", "fenergan"),     # ph -> f
    ("valance", "walance"),        # w -> v
    ("cefixime", "sefiksime"),     # soft c, x -> ks
    ("thyronorm", "tyronorm"),     # th -> t
    ("deeplac", "diplak"),         # ee -> i, c -> k
    ("shelcal", "selkal"),         # sh -> s
    ("roozo", "ruzo"),             # oo -> u
    ("dolly", "doli"),             # double letters, final y
])
def test_indian_normalize_merges(a, b):
    assert indian_normalize(a) == indian_normalize(b)


def test_indian_normalize_keeps_different_names_apart():
    assert indian_normalize("olvance") != indian_normalize("oleanz")
    assert indian_normalize("telma") == "telma"


def test_indian_rules_are_documented():
    assert all(len(r) == 3 and r[2] for r in RULES)


def test_handwriting_confusables_cost_less():
    assert hw_similarity("amox", "arnox") > 0.9          # rn ~ m
    assert hw_similarity("dolo", "clolo") > 0.9          # cl ~ d
    assert hw_similarity("lasix", "losix") > hw_similarity("lasix", "lusix")   # a~o cheap, a~u not
    assert hw_similarity("abc", "abc") == 1.0
    assert hw_similarity("", "") == 1.0
    assert hw_similarity("abc", "") == 0.0


def test_pairwise_features_shapes_and_ranges():
    f = features_for_strings(["olvance", "zincovit", "telma", "ab"], ["oleanz", "jincovit", "telmikind", "ab"])
    assert set(f) == set(FEATURES)
    for k in FEATURES:
        assert len(f[k]) == 4
    for k in ("lev", "dl", "jw", "lcs", "dice2", "dice3", "hw", "ind_lev", "ind_jw"):
        assert np.all((f[k] >= 0) & (f[k] <= 1.0001)), k
    assert f["lev"][3] == 1.0 and f["dice3"][3] == 1.0      # identical short strings
    assert f["ind_lev"][1] == 1.0 and f["lev"][1] < 1.0      # Indian accent merges z/j
    assert f["prefix"][2] == 4 and f["suffix"][0] == 0
    assert f["len_diff"][2] == 4


def test_variant_features():
    from dawasafe.features.pairwise import FeatureBuilder
    fb = FeatureBuilder(["pan", "panzol"])
    f = fb.compute([0, 0, 0], [0, 0, 1], ["", "d", ""], ["d", "dsr", ""])
    assert list(f["same_stem"]) == [1, 1, 0]
    assert list(f["variant_differs"]) == [1, 1, 0]
    assert list(f["suffix_extension"]) == [1, 0, 0]
