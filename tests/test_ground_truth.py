"""Tests for ground-truth matching helpers, using a tiny in-memory index."""
import pandas as pd

from dawasafe.data.ground_truth import (KaggleIndex, composition_agreement, ingredient_same, uncheckable_generic,
                                        match_brand, verify_generic)
from dawasafe.data.normalize import key_alnum, key_nonum


def _index(products):
    names = [p[0] for p in products]
    return KaggleIndex(pd.DataFrame({
        "name": names, "key_alnum": [key_alnum(n) for n in names],
        "key_nonum": [key_nonum(n) for n in names],
        "ingredients": [tuple(sorted(p[1])) for p in products],
        "discontinued": [False] * len(names)}))


IDX = _index([
    ("Olvance 20 Tablet", ["olmesartan medoxomil"]),
    ("Oleanz 5 Tablet", ["olanzapine"]),
    ("Allegra 120mg Tablet", ["fexofenadine"]),
    ("Antac 150mg Tablet", ["ranitidine"]),
    ("Medzol 1mg Injection", ["midazolam"]),
    ("Quinine 300mg Tablet", ["quinine"]),
])


def test_ingredient_same():
    assert ingredient_same("amoxicillin", "amoxycillin")
    assert ingredient_same("cephalexin", "cefalexin")
    assert ingredient_same("ferrous sulphate", "ferrous sulfate")
    assert ingredient_same("olmesartan", "olmesartan medoxomil")
    assert ingredient_same("amphotericin b", "liposomal amphotericin b")
    assert not ingredient_same("quinidine", "quinine")
    assert not ingredient_same("vitamin c", "vitamin d3")


def test_composition_agreement():
    assert composition_agreement(["amlodipine", "atenolol"], ["atenolol", "amlodipine"]) == "full"
    assert composition_agreement(["nimesulide", "serratiopeptidase"], ["nimesulide"]) == "partial"
    assert composition_agreement(["diclofenac"], ["nandrolone decanoate"]) == "none"
    assert composition_agreement([], ["x"]) == "n/a"


def test_exact_match_and_composition():
    m = match_brand("Olvance", "Olmesartan", IDX)
    assert m["status"] == "exact" and m["composition_agreement"] == "full"


def test_same_name_different_drug_is_exact_with_no_agreement():
    m = match_brand("Medzol", "Pantoprazole", IDX)
    assert m["status"] == "exact" and m["composition_agreement"] == "none"


def test_fuzzy_spelling_variant_accepted():
    m = match_brand("Allergra", "Fexofenadine", IDX)
    assert m["status"] == "fuzzy" and m["kaggle_name"].startswith("Allegra")


def test_fuzzy_different_first_letter_needs_review():
    # Zantac vs Antac: same generic, but a different brand
    assert match_brand("Zantac", "ranitidine", IDX)["status"] == "needs_review"


def test_fuzzy_partner_with_other_drug_needs_review():
    # a LASA partner must never be accepted as the brand itself
    assert match_brand("Olvanz", "Olanzapine", IDX)["status"] == "needs_review"


def test_generic_name_status_is_strict():
    assert match_brand("Quinine", "Quinine", IDX)["status"] in ("exact", "generic_name")
    assert match_brand("Quinidine", "Quinidine", IDX)["status"] != "generic_name"


def test_verify_generic():
    m = match_brand("Olvance", "Olmesartan (likely)", IDX)
    assert verify_generic("Olmesartan (likely)", m) == ("olmesartan medoxomil", "confirmed")
    assert verify_generic("Olmesartan", m) == ("", "")


def test_general_categories_match_their_members():
    assert ingredient_same("enzymes", "pancreatin")
    assert ingredient_same("pancreatin", "enzymes")
    assert ingredient_same("antacid", "aluminium hydroxide")
    assert ingredient_same("multivitamin", "zinc") and ingredient_same("multivitamine", "cyanocobalamin")
    assert ingredient_same("vitamins a d e", "cholecalciferol")
    assert not ingredient_same("enzymes", "paracetamol")
    assert not ingredient_same("antacid", "rabeprazole")
    assert composition_agreement(["enzymes"], ["pancreatin"]) == "full"
    assert composition_agreement(["multivitamin", "zinc"], ["zinc", "nicotinamide"]) == "full"
    assert uncheckable_generic(["ayurvedic medicine"]) and not uncheckable_generic(["enzymes"])
