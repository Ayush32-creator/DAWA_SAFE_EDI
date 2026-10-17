"""Tests for the quick confirmation sheet: best guess, write -> tick -> read -> apply."""
import pandas as pd
import pytest
from openpyxl import load_workbook

from dawasafe.data.normalize import key_alnum, key_nonum
from dawasafe.data.ground_truth import KaggleIndex
from dawasafe.data.review import (NOT_FOUND, ReviewError, best_guess, parse_note_product, read_quick_confirm,
                                  resolve_note_product,
                                  write_quick_confirm, SHEET_COLS)
from dawasafe.data.test_sets import add_decision_columns, apply_review


def _index(products):
    names = [p[0] for p in products]
    return KaggleIndex(pd.DataFrame({
        "name": names, "key_alnum": [key_alnum(n) for n in names], "key_nonum": [key_nonum(n) for n in names],
        "ingredients": [tuple(sorted(p[1])) for p in products], "discontinued": [False] * len(names)}))


AZ = _index([("Fasigyn 500mg Tablet", ["tinidazole"]), ("Zedex Lozenges", ["dextromethorphan"]),
             ("Acemin Tablet", ["lisinopril"])])


def test_guess_similar_name_same_drug():
    g = best_guess("Fasizyn", "Tinidazole", "fasigyn (86)", "", "", AZ)
    assert g["best_guess"] == "Fasigyn 500mg Tablet" and "same drug" in g["reason"]


def test_guess_not_found_when_drug_differs():
    g = best_guess("Acein", "Enalapril", "acemin (91)", "", "", AZ)
    assert g["best_guess"] == NOT_FOUND and "lisinopril" in g["reason"]


def test_guess_same_stem_without_generic():
    g = best_guess("Zedex SF", "(verify)", "zedex (83)", "", "", AZ)
    assert g["best_guess"] == "Zedex Lozenges" and "could not be checked" in g["reason"]


def test_guess_mohneesh7_exact():
    g = best_guess("Mala-D", "Levonorgestrel+Ethinyloestradiol", "", "Mala-D",
                   "ethinylestradiol + levonorgestrel", AZ)
    assert g["guess_source"] == "mohneesh7"


def _sheet_rows():
    base = {c: "" for c in SHEET_COLS}
    return pd.DataFrame([
        {**base, "confirm_id": "P1-a", "kind": "match", "pair_id": "P1", "side": "a", "brand": "Fasizyn",
         "best_guess": "Fasigyn 500mg Tablet", "guess_composition": "tinidazole", "guess_source": "A-Z"},
        {**base, "confirm_id": "P1-b", "kind": "match", "pair_id": "P1", "side": "b", "brand": "Acein",
         "best_guess": NOT_FOUND},
        {**base, "confirm_id": "P2-b-correction", "kind": "correction", "pair_id": "P2", "side": "b",
         "brand": "Clozine", "best_guess": "composition is chlorpromazine", "guess_composition": "chlorpromazine"},
        {**base, "confirm_id": "P3-a", "kind": "match", "pair_id": "P3", "side": "a", "brand": "X",
         "best_guess": "Y Tablet", "guess_composition": "y"},
    ])


def _tick(path, ticks):
    wb = load_workbook(path)
    ws = wb["confirm"]
    col = SHEET_COLS.index("confirm") + 1
    for row_no, v in ticks.items():
        ws.cell(row=row_no, column=col, value=v)
    wb.save(path)


def test_round_trip(tmp_path):
    f = tmp_path / "quick_confirm.xlsx"
    write_quick_confirm(_sheet_rows(), f)
    _tick(f, {2: "Yes", 3: "No", 4: "yes"})          # P3-a left blank
    d = read_quick_confirm(f).set_index("confirm_id")
    assert list(d.index) == ["P1-a", "P1-b", "P2-b-correction"]
    assert d.loc["P1-a", "decision_match"] == "suggested_correct"
    assert d.loc["P1-b", "decision_match"] == "not_found"
    assert d.loc["P2-b-correction", "decision_composition_source"] == "kaggle"

    matched = pd.DataFrame([{
        "pair_id": "P1", "brand_a": "Fasizyn", "brand_b": "Acein", "generic_a": "Tinidazole",
        "generic_b": "Enalapril", "different_drug": "Yes", "in_kaggle_a": "needs_review",
        "in_kaggle_b": "needs_review", "kaggle_name_a": "", "kaggle_name_b": "x", "kaggle_composition_a": "",
        "kaggle_composition_b": "y", "composition_conflict_a": False, "composition_conflict_b": False,
        "generic_verified_a": "", "generic_verified_b": ""}])
    out = add_decision_columns(apply_review(matched, d.reset_index())).iloc[0]
    assert out["in_kaggle_a"] == "reviewed_match" and out["kaggle_name_a"] == "Fasigyn 500mg Tablet"
    assert out["kaggle_source_a"] == "A-Z"
    assert out["in_kaggle_b"] == "reviewed_not_found" and out["kaggle_name_b"] == ""


def test_match_no_means_not_found(tmp_path):
    f = tmp_path / "quick_confirm.xlsx"
    write_quick_confirm(_sheet_rows(), f)
    _tick(f, {2: "No", 4: "No"})
    d = read_quick_confirm(f).set_index("confirm_id")
    assert d.loc["P1-a", "decision_match"] == "not_found"
    assert d.loc["P2-b-correction", "decision_composition_source"] == "published"


def test_invalid_tick(tmp_path):
    f = tmp_path / "quick_confirm.xlsx"
    write_quick_confirm(_sheet_rows(), f)
    _tick(f, {2: "maybe"})
    with pytest.raises(ReviewError):
        read_quick_confirm(f)


# ---------------------------------------------------------------- team notes on "No" rows

def test_parse_note_product():
    assert parse_note_product("Exists: Acein 10mg (enalapril), PharmEasy, made by Tachyon.") == \
        ("Acein 10mg", "enalapril")
    assert parse_note_product("“Not Dfax. Brand exists as ‘Dax LA’ (cefadroxil + probenecid, DWD); "
                              "search A-Z.”") == ("Dax LA", "cefadroxil + probenecid")
    assert parse_note_product("“Match = Farizyme Tablet (pancreatin)”.") == ("Farizyme Tablet", "pancreatin")
    assert parse_note_product("Exists: Hermin Infusion (amino acids: lysine, threonine), Alembic.") == \
        ("Hermin Infusion", "lysine + threonine")
    assert parse_note_product("[Claude web check] Different brand; only the drug matches.") is None
    assert parse_note_product("No Ika (cetirizine + pseudoephedrine) found online.") is None
    assert parse_note_product("anything", "P16-b") == ("Diovol", "")      # explicit override


def test_resolve_note_product_in_kaggle_and_outside():
    az = _index([("Dax LA 500 mg/500 mg Tablet", ["cefadroxil", "probenecid"]),
                 ("Vorth TP 50mg Tablet", ["tapentadol"]), ("Diovol Forte Suspension", ["aluminium hydroxide"])])
    imd = _index([("Other", ["x"])])
    hit = resolve_note_product("Dax LA", "cefadroxil + probenecid", "Cefadroxil", az, imd)
    assert hit["decision_match"] == "suggested_correct" and hit["resolved_source"] == "A-Z"
    # same stem 'vorth' but a different variant and drug: not accepted
    out = resolve_note_product("Vorth P 40mg Injection", "parecoxib", "Parecoxib", az, imd)
    assert out["decision_match"] == "outside_kaggle" and out["resolved_kaggle_composition"] == "parecoxib"
    # a product range without a variant accepts any variant of the stem
    rng = resolve_note_product("Diovol", "", "antacid", az, imd)
    assert rng["resolved_kaggle_name"] == "Diovol Forte Suspension"
    # no composition in the note: the published generic is used
    pub = resolve_note_product("Digene Gel", "", "Simethicone", az, imd)
    assert pub["decision_match"] == "outside_kaggle" and pub["resolved_kaggle_composition"] == "simethicone"


def test_no_row_with_note_becomes_outside_kaggle(tmp_path):
    rows = _sheet_rows()
    rows.loc[1, "notes"] = "Exists: Acein 10mg (enalapril), PharmEasy."
    f = tmp_path / "quick_confirm.xlsx"
    write_quick_confirm(rows, f)
    _tick(f, {3: "No", 4: "Yes"})
    d = read_quick_confirm(f, AZ, _index([("Other", ["x"])])).set_index("confirm_id")
    assert d.loc["P1-b", "decision_match"] == "outside_kaggle"
    assert read_quick_confirm(f).set_index("confirm_id").loc["P1-b", "decision_match"] == "not_found"

    matched = pd.DataFrame([{
        "pair_id": pid, "brand_a": "A", "brand_b": b, "generic_a": "ga", "generic_b": g,
        "different_drug": "Yes", "in_kaggle_a": "exact", "in_kaggle_b": st, "kaggle_name_a": "A Tab",
        "kaggle_name_b": "x", "kaggle_composition_a": "ga", "kaggle_composition_b": kc,
        "kaggle_all_compositions_a": "ga", "kaggle_all_compositions_b": kc,
        "composition_conflict_a": False, "composition_conflict_b": cf,
        "generic_verified_a": "", "generic_verified_b": ""}
        for pid, b, g, st, kc, cf in (("P1", "Acein", "Enalapril", "needs_review", "lisinopril", False),
                                      ("P2", "Clozine", "Chlomipramine", "exact", "chlorpromazine", True))])
    out = add_decision_columns(apply_review(matched, d.reset_index())).set_index("pair_id")
    assert out.loc["P1", "in_kaggle_b"] == "outside_kaggle" and out.loc["P1", "kaggle_name_b"] == ""
    assert out.loc["P1", "generic_current_b"] == "enalapril"
    assert out.loc["P1", "generic_current_source_b"] == "team_note"
    # a correction row alone (no match decision) is applied
    assert out.loc["P2", "review_composition_source_b"] == "kaggle"
    assert out.loc["P2", "generic_current_source_b"] == "review_kaggle"
