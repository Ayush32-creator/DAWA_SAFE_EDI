"""Tests for Phase 4 helpers: metrics, monotone constraints, danger tiers, query candidates."""
import numpy as np
import pandas as pd

from dawasafe.models.metrics import (best_f1_threshold, cluster_bootstrap_ci, expected_rank, fleiss_kappa,
                                     ranking_metrics)
from dawasafe.models.pairdata import name_features, unordered_key
from dawasafe.models.train import monotone_constraints
from dawasafe.pairs.query import CandidateIndex
from dawasafe.risk.danger import danger_levels, load_config, tiers


def test_expected_rank_counts_ties_half():
    assert expected_rank(0.9, np.array([0.1, 0.2])) == 1.0
    assert expected_rank(0.5, np.array([0.5, 0.5, 0.9])) == 3.0     # 1 + 1 better + 0.5 * 2 ties
    m = ranking_metrics(np.array([1.0, 2.0, 20.0]))
    assert abs(m["MRR"] - (1 + 0.5 + 0.05) / 3) < 1e-9 and m["R@1"] == 1 / 3 and m["R@20"] == 1.0


def test_best_f1_threshold():
    y = np.array([0, 0, 1, 1])
    assert best_f1_threshold(y, np.array([0.1, 0.2, 0.8, 0.9])) == 0.8


def test_cluster_bootstrap_resamples_whole_prescriptions():
    # rx a: 9 lines all correct; rx b: 1 line wrong. Line-level mean 0.9, but every resample
    # keeps whole prescriptions, so the only possible values are 1.0, 0.9 and 0.0.
    d = pd.DataFrame({"rx_id": ["a"] * 9 + ["b"], "correct": [1] * 9 + [0]})
    lo, hi = cluster_bootstrap_ci(d, "rx_id", lambda x: x.correct.mean(), n=500)
    assert lo == 0.0 and hi == 1.0
    lo, hi = cluster_bootstrap_ci(pd.DataFrame({"rx_id": list("abc"), "correct": [1, 1, 1]}), "rx_id",
                                  lambda x: x.correct.mean(), n=50)
    assert lo == hi == 1.0


def test_monotone_constraints():
    c = dict(zip(["lev", "len_diff", "same_stem", "ind_jw"], monotone_constraints(["lev", "len_diff", "same_stem", "ind_jw"])))
    assert c == {"lev": 1, "len_diff": -1, "same_stem": 0, "ind_jw": 1}


def test_unordered_key_and_name_features():
    assert unordered_key("a", "", "b", "d") == unordered_key("b", "d", "a", "")
    f = name_features(["Pan 40", "Olvance"], ["Pan-D", "Oleanz"])
    assert f.loc[0, "same_stem"] == 1 and f.loc[0, "suffix_extension"] == 1
    assert f.loc[1, "same_stem"] == 0 and 0 < f.loc[1, "lev"] < 1


def test_danger_and_tiers():
    cfg = load_config()
    rel = np.array(["same_composition", "different_class", "diff_ingredients_class_unknown",
                    "diff_ingredients_same_class", "same_composition"])
    ha = np.array([0, 1, 0, 0, 1])
    d = danger_levels(rel, ha, cfg)
    assert list(d.round(2)) == [0.1, 1.0, 0.7, 0.6, 0.1]          # high-alert ignored for same composition
    assert danger_levels(rel, ha, cfg, class_unknown=0.4)[2] == np.float32(0.4)
    t = tiers(np.array([0.9, 0.9, 0.9, 0.9, 0.1]), 0.5, d, cfg)
    assert list(t) == ["Low", "Critical", "High", "Moderate", "Low"]


def test_query_candidates_find_close_names():
    idx = CandidateIndex(["olvance", "oleanz", "zincovit", "paracip", "olmezest"])
    c = idx.candidates(["olvanse"])[0]
    assert 0 in c                                                    # olvance


def test_generic_named_stems():
    from dawasafe.risk.audit_filters import generic_named
    assert generic_named("davaindia gliclazide+metformin", "gliclazide + metformin")
    assert generic_named("tramadol hydrochloride", "tramadol")
    assert not generic_named("pantocid", "pantoprazole")
    assert not generic_named("olvance", "olmesartan")


def test_fleiss_kappa():
    # perfect agreement -> 1; Wikipedia example (10 items, 14 raters, 5 categories) -> 0.210
    assert fleiss_kappa(np.array([[3, 0], [0, 3], [3, 0]])) == 1.0
    wiki = np.array([[0, 0, 0, 0, 14], [0, 2, 6, 4, 2], [0, 0, 3, 5, 6], [0, 3, 9, 2, 0], [2, 2, 8, 1, 1],
                     [7, 7, 0, 0, 0], [3, 2, 6, 3, 0], [2, 5, 3, 2, 2], [6, 5, 2, 1, 0], [0, 2, 2, 3, 7]])
    assert round(fleiss_kappa(wiki), 3) == 0.210
