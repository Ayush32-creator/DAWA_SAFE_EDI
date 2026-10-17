"""Tests for the ground-truth test-set split."""
import pandas as pd

from dawasafe.data.test_sets import brand_name_reuse, build_test_sets, identical_name


def _row(pid, a, b, use_for="", us="", sa="exact", sb="exact", dd="Yes", conflict_b=False):
    return {"pair_id": pid, "brand_a": a, "brand_b": b, "use_for": use_for, "likely_us_brand": us,
            "in_kaggle_a": sa, "in_kaggle_b": sb, "generic_a": "ga", "generic_b": "gb",
            "different_drug": dd, "kaggle_name_a": "", "kaggle_name_b": "",
            "kaggle_composition_a": "ka", "kaggle_composition_b": "kb",
            "generic_verified_a": "", "generic_verified_b": "",
            "composition_conflict_a": False, "composition_conflict_b": conflict_b}


def test_identical_name():
    assert identical_name("Medzol", "Medzol")
    assert identical_name("Ac2", "Ac-2")
    assert not identical_name("Olvance", "Oleanz")
    assert not identical_name("Pan", "Pan-D")


def test_split_rules():
    df = pd.DataFrame([
        _row("A", "Olvance", "Oleanz"),
        _row("B", "Allegra", "Viagra", us="Yes"),
        _row("C", "Avil 25mg", "Lasix 40mg", use_for="Packaging only"),
        _row("D", "Volix 0.3mg", "Volix 0.2mg", use_for="Strength confusion"),
        _row("E", "Medzol", "Medzol"),
        _row("F", "Telmikind 40mg", "Telmikind H", use_for="Brand extension", sb="needs_review"),
    ])
    s = build_test_sets(df)
    assert list(s["indian_test"]["pair_id"]) == ["A", "F"]
    assert list(s["strength"]["pair_id"]) == ["D"]
    assert list(s["same_name"]["pair_id"]) == ["E"]   # strength pair D is not a same-name case
    assert set(s["excluded"]["pair_id"]) == {"B", "C", "D", "E"}
    f = s["indian_test"].set_index("pair_id").loc["F"]
    assert f["any_needs_review"] and not f["both_found_in_kaggle"]


def test_team_decisions():
    df = pd.DataFrame([
        _row("P03", "Ac2", "Ac-2"),                                  # forced into the name test
        _row("M29", "Clomine", "Clozine", dd="No", conflict_b=True),  # pending correction
        _row("X", "Foo", "Bar", sb="needs_review"),                   # name-only pair
    ])
    s = build_test_sets(df)
    t = s["indian_test"].set_index("pair_id")
    assert set(t.index) == {"P03", "M29", "X"} and s["same_name"].empty
    assert t.loc["M29", "same_drug_pair"] and not t.loc["X", "same_drug_pair"]
    assert t.loc["M29", "generic_b"] == "gb"                       # published value kept
    assert t.loc["M29", "generic_corrected_b"] == "chlorpromazine"
    assert t.loc["M29", "generic_corrected_status_b"] == "pending_review"
    assert t.loc["M29", "generic_current_b"] == "kb"               # current A-Z drug for danger
    assert t.loc["M29", "generic_current_source_b"] == "az_current"
    assert t.loc["X", "use_name_test"] and not t.loc["X", "use_kaggle_tasks"]


def test_team_brand_reuse_listed_and_not_open():
    df = pd.DataFrame([
        _row("M05", "Dan", "Dax"),                                    # team-confirmed reuse
        _row("M35", "Oceph", "Oceph"),                                # same-name pair, still listed
        _row("W02", "Intac", "Intax", conflict_b=True),               # automatic, unconfirmed
    ])
    df.loc[0, "composition_conflict_a"] = True
    df["notes"], df["sheet"] = "", "S"
    df["kaggle_all_compositions_a"] = df["kaggle_all_compositions_b"] = ""
    s = build_test_sets(df)
    assert not s["all"].set_index("pair_id").loc["M05", "any_needs_review"]
    assert s["all"].set_index("pair_id").loc["W02", "any_needs_review"]
    r = brand_name_reuse(s["all"]).set_index(["pair_id", "side"])
    assert r.loc[("M05", "a"), "interpretation"] == "brand-name reuse (team-confirmed)"
    assert not r.loc[("M35", "a"), "in_name_test"]
    assert r.loc[("W02", "b"), "interpretation"] == "possible brand-name reuse (unconfirmed)"
