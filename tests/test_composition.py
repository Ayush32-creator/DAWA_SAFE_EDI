"""Tests for composition parsing and ingredient normalisation."""
from dawasafe.data.composition import composition_keys, parse_part, parse_parts, split_imd
from dawasafe.data.normalize import base_ingredient, normalize_ingredient


def test_normalize_ingredient():
    assert normalize_ingredient("Amoxycillin  (500mg)") == "amoxicillin"
    assert normalize_ingredient("Magnesium Sulphate") == "magnesium sulfate"
    assert normalize_ingredient("Tazobactum") == "tazobactam"
    assert normalize_ingredient("Acetaminophen") == "paracetamol"
    # different drugs must stay different
    assert normalize_ingredient("Arteether") != normalize_ingredient("Artemether")
    assert normalize_ingredient("Vitamin B12") != normalize_ingredient("Vitamin B2")


def test_base_ingredient():
    assert base_ingredient("metoprolol succinate") == "metoprolol"
    assert base_ingredient("olmesartan medoxomil") == "olmesartan"
    assert base_ingredient("potassium citrate") == "potassium citrate"   # nothing left -> keep


def test_parse_part_dose():
    assert parse_part("Progesterone (Natural Micronized) (25mg)") == ("progesterone", "25mg")
    assert parse_part("Clotrimazole (1% w/w) ") == ("clotrimazole", "1%w/w")


def test_split_imd_and_keys():
    pairs = split_imd("Amoxycillin (500mg) + Clavulanic Acid (125mg)")
    assert pairs == [("amoxicillin", "500mg"), ("clavulanic acid", "125mg")]
    k = composition_keys(parse_parts(["Metoprolol Succinate (25mg)", "Telmisartan (40mg)", None]))
    assert k["ingredients"] == "metoprolol succinate + telmisartan"
    assert k["base_ingredients"] == "metoprolol + telmisartan"
    assert k["doses"] == "metoprolol succinate 25mg + telmisartan 40mg"
    assert k["n_ingredients"] == 2
