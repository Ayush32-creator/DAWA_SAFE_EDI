"""Tests for the high-alert matcher and composition labels (no ISMP file needed)."""
import pandas as pd

from dawasafe.features.labels import build_profiles, pair_labels, relation
from dawasafe.risk.high_alert import CLASS_PATTERNS, HighAlertMatcher, load_rules

RULES = pd.DataFrame([
    {"kind": "name", "key": "warfarin", "item": "anticoagulants", "route": "any"},
    {"kind": "name", "key": "potassium chloride", "item": "potassium chloride inj", "route": "injection"},
    {"kind": "name", "key": "lidocaine", "item": "antiarrhythmics", "route": "injection"},
    {"kind": "class", "key": CLASS_PATTERNS["sulfonylurea hypoglycemics"], "item": "sulfonylureas", "route": "any"},
])


def test_high_alert_matcher():
    m = HighAlertMatcher(RULES)
    assert m.match("warfarin") == "anticoagulants"
    assert m.match("glimepiride + metformin", "Sulfonylureas (Insulin Secretogogues)") == "sulfonylureas"
    assert m.match("potassium chloride", form="oral solution") == ""             # route rule
    assert m.match("potassium chloride", form="injection") == "potassium chloride inj"
    assert m.match("lidocaine", "Local anaesthetic (Amides)", form="injection") == ""   # exclusion
    assert m.match("cytarabine", therapeutic_class="ANTI NEOPLASTICS") == "chemotherapeutic agents"
    assert m.match("paracetamol") == ""


def test_relation_order():
    assert relation("a", "a", "a 5mg", "a 5mg", "X", "X") == "same_composition"
    assert relation("a", "a", "a 5mg", "a 10mg", "X", "X") == "same_ingredients_diff_dose"
    assert relation("a", "b", "", "", "X", "X") == "diff_ingredients_same_class"
    assert relation("a", "b", "", "", "X", "Y") == "different_class"
    assert relation("a", "b", "", "", "", "Y") == "diff_ingredients_class_unknown"


def _brands():
    rows = [
        ("olvance", "", False, "olmesartan", "olmesartan 20mg", "CARDIAC", "ARB", ""),
        ("olvance", "", False, "olmesartan", "olmesartan 20mg", "CARDIAC", "ARB", ""),
        ("olvance", "h", False, "hydrochlorothiazide + olmesartan", "x", "CARDIAC", "ARB", ""),
        ("oleanz", "", False, "olanzapine", "olanzapine 5mg", "NEURO CNS", "Atypical", ""),
        ("oleanz", "", True, "fluoxetine + olanzapine", "y", "NEURO CNS", "Atypical", ""),   # discontinued
        ("warf", "", False, "warfarin", "warfarin 5mg", "BLOOD RELATED", "Coumarin", "anticoagulants"),
    ]
    df = pd.DataFrame(rows, columns=["stem", "variant", "is_discontinued", "base_ingredients", "doses",
                                     "therapeutic_class", "action_class", "high_alert"])
    df["is_junk"] = False
    df["is_exact_duplicate"] = False
    return df


def test_profiles_and_labels():
    prof = build_profiles(_brands(), ["stem"]).set_index("stem")
    assert prof.loc["olvance", "primary_ingredients"] == "olmesartan"
    assert prof.loc["oleanz", "primary_ingredients"] == "olanzapine"     # live products preferred
    assert prof.loc["olvance", "n_compositions"] == 2
    assert prof.loc["warf", "high_alert"] == "anticoagulants"
    lab = pair_labels(prof.loc[["olvance", "olvance"]].reset_index(), prof.loc[["oleanz", "warf"]].reset_index())
    assert list(lab["label_relation"]) == ["different_class", "different_class"]
    assert list(lab["label_either_high_alert"]) == [0, 1]
    units = build_profiles(_brands(), ["stem", "variant"]).set_index(["stem", "variant"])
    assert units.loc[("olvance", "h"), "primary_ingredients"] == "hydrochlorothiazide + olmesartan"


def test_opioid_class_ingredients(tmp_path):
    """data_issues row 49: an ISMP class with no examples still matches combinations by ingredient."""
    csv = tmp_path / "ha.csv"
    pd.DataFrame([{"item": "opioids", "type": "class", "setting": "acute", "examples": "",
                   "qualifier": "all routes of administration (oral, sublingual, parenteral, transdermal)",
                   "parent": "", "raw": "opioids, all routes of administration", "source": "test"}]).to_csv(csv, index=False)
    m = HighAlertMatcher(load_rules(csv))
    assert m.match("paracetamol + tramadol") == "opioids"                  # no action class needed
    assert m.match("chlorpheniramine maleate + codeine phosphate") == "opioids"
    assert m.match("tapentadol", form="tablet") == "opioids"               # all routes
    assert m.match("dextromethorphan + phenylephrine") == ""               # not in the class list
    assert m.match("apomorphine") == ""                                    # whole-word match only
