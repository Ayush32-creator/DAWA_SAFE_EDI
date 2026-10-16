"""Round-trip test of the review workflow: write sheet -> fill -> read -> apply."""
import pandas as pd
import pytest
from openpyxl import load_workbook

from dawasafe.data.review import (DECISION_COLS, N_CANDIDATES, ReviewError, read_completed,
                                  split_parts, write_review_xlsx)
from dawasafe.data.test_sets import add_decision_columns, apply_review


def _rows():
    base = {"sheet": "X", "published_generic": "", "partner_brand": "", "partner_generic": "",
            "why_review": "", "auto_status": "needs_review", "az_compositions_under_this_name": "",
            "published_correction": "", "mohneesh7_match": "", "workbook_note": ""}
    recs = []
    for pid, side, brand, sugg, comp in [("P1", "a", "Foo", "Foo 10 Tablet", "x"),
                                         ("P1", "b", "Bar", "", ""),
                                         ("P2", "a", "Baz", "Baz Tablet", "y")]:
        r = {**base, "review_id": f"{pid}-{side}", "pair_id": pid, "side": side, "brand": brand,
             "suggested_kaggle_name": sugg, "suggested_composition": comp}
        for k in range(1, N_CANDIDATES + 1):
            r[f"candidate_{k}"] = "Barr Tablet [score 89] = z" if k == 1 else ""
            r[f"_cand{k}_name"] = "Barr Tablet" if k == 1 else ""
            r[f"_cand{k}_composition"] = "z" if k == 1 else ""
        r.update({c: "" for c in DECISION_COLS})
        recs.append(r)
    return pd.DataFrame(recs)


def _fill(path, values):
    wb = load_workbook(path)
    ws = wb["review"]
    hdr = [c.value for c in ws[1]]
    for row_no, cols in values.items():
        for col, v in cols.items():
            ws.cell(row=row_no, column=hdr.index(col) + 1, value=v)
    wb.save(path)


def test_split_keeps_pairs_together():
    parts = split_parts(_rows(), 2)
    assert sorted(len(p) for p in parts) == [1, 2]
    assert all(p["pair_id"].nunique() == 1 for p in parts)


def test_round_trip(tmp_path):
    f = tmp_path / "review_part1.xlsx"
    write_review_xlsx(_rows(), f, 1, 1)
    _fill(f, {2: {"decision_match": "suggested_correct", "decision_composition_source": "published",
                  "reviewer": "A"},
              3: {"decision_match": "candidate_1", "reviewer": "B"}})   # row 4 left blank
    d = read_completed([f], {})
    assert list(d["review_id"]) == ["P1-a", "P1-b"]
    assert d.set_index("review_id").loc["P1-b", "resolved_kaggle_name"] == "Barr Tablet"

    matched = pd.DataFrame([{
        "pair_id": "P1", "brand_a": "Foo", "brand_b": "Bar", "generic_a": "pub", "generic_b": "g",
        "different_drug": "Yes", "in_kaggle_a": "exact", "in_kaggle_b": "needs_review",
        "kaggle_name_a": "Foo 10 Tablet", "kaggle_name_b": "", "kaggle_composition_a": "x",
        "kaggle_composition_b": "", "composition_conflict_a": True, "composition_conflict_b": False,
        "generic_verified_a": "", "generic_verified_b": ""}])
    out = add_decision_columns(apply_review(matched, d)).iloc[0]
    assert out["in_kaggle_b"] == "reviewed_match" and out["kaggle_name_b"] == "Barr Tablet"
    assert out["generic_current_a"] == "pub" and out["generic_current_source_a"] == "review_published"
    assert not out["composition_conflict_a"]


def test_validation_errors(tmp_path):
    f = tmp_path / "review_part1.xlsx"
    write_review_xlsx(_rows(), f, 1, 1)
    _fill(f, {2: {"decision_match": "suggested_correct"},                    # no reviewer
              3: {"decision_match": "other_name", "decision_kaggle_name": "Nope", "reviewer": "B"}})
    with pytest.raises(ReviewError) as e:
        read_completed([f], {"foo tablet": "x"})
    assert "reviewer name missing" in str(e.value) and "not an exact A-Z product name" in str(e.value)
