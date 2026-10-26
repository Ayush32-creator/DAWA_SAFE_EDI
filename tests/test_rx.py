"""Tests for the prescription pipeline: synthetic generator (5a), matching (5b), alerts and context (5c)."""
import numpy as np
import pandas as pd
from PIL import Image

from dawasafe.rx.alerts import (EXTENSION, KNOWN, POSSIBLE, AlertIndex, Partner, coarse_form, context_likelihood,
                                different_company, dose_note, extension_escalation, fmt_strengths, norm_strength, verdict)
from dawasafe.rx.degrade import degrade
from dawasafe.rx.match import BrandMatcher, clean_line, name_part
from dawasafe.rx.pipeline import check_prescription, check_typed
from dawasafe.rx.synth import Med, printed_name, render


def test_printed_name_moves_form_to_front():
    assert printed_name("Teldil R 40 mg/2.5 mg Tablet", "tablet") == "Tab. Teldil R 40 mg/2.5 mg"
    assert printed_name("Clindafin N Gel", "gel") == "Gel Clindafin N"
    assert printed_name("Zingcef S 1000mg/500mg Injection", "injection") == "Inj. Zingcef S 1000mg/500mg"


def _meds():
    return [Med("Olvance 20mg Tablet", "olvance", "", "20mg", "tablet", "Tab. Olvance 20mg", "1-0-1", "x 5 days", "")]


def test_render_records_medicine_box_and_footer():
    img, boxes, people = render("numbered_list", "narrow", _meds(), np.random.default_rng(0))
    meds = [b for b in boxes if b["tag"] == "medicine"]
    assert len(meds) == 1 and "Olvance" in meds[0]["text"]
    assert "fictional" in people["doctor"]


def test_degrade_is_reproducible():
    img = Image.new("RGB", (200, 300), (250, 250, 250))
    a, pa = degrade(img, "hard", np.random.default_rng(1))
    b, pb = degrade(img, "hard", np.random.default_rng(1))
    assert pa == pb and np.array_equal(np.asarray(a), np.asarray(b))
    assert pa["shadow"] and pa["jpeg"] <= 60


# ---- Phase 5b/5c: matching, alerts, pipeline (small in-memory tables, no data files) ----


def test_name_part_cuts_dosing_and_price_columns():
    assert name_part("Olvance 20mg 1-0-1 x 5 days after food") == "Olvance 20mg"
    assert name_part("Pan D SOS") == "Pan D"
    assert name_part("Dolo 650mg 32.50") == "Dolo 650mg"
    # word boundaries: 'sos' / 'continue' inside a brand name must not cut it
    assert name_part("Sosrin 10mg") == "Sosrin 10mg"
    assert name_part("Continuex Gel") == "Continuex Gel"


def _matcher():
    return BrandMatcher(["olvance", "oleanz", "pan", "gemcal", "ac2"])


def test_matcher_fixes_ocr_errors_and_reads_forms():
    m = _matcher()
    got = m.match_segments([{"text": "1. Tab. Olvanee 20mg 1-0-1"}, {"text": "Patient: Test"},
                            {"text": "Nasal Spray Gemcal"}, {"text": "Tab. Pan D 40mg"}])
    assert [(x.stem, x.variant, x.strength, x.form) for x in got] == [
        ("olvance", "", "20mg", "tablet"), ("gemcal", "", "", "nasal spray"), ("pan", "d", "40mg", "tablet")]
    assert got[0].score < 100 and got[2].score == 100


def test_strength_and_form_normalisation():
    assert norm_strength("40 MG") == "40mg"
    assert coarse_form("oral suspension") == "suspension"


def _index():
    partners = pd.DataFrame([
        {"stem": "olvance", "variant": "", "partner": "oleanz", "partner_variant": "", "partner_display": "Oleanz",
         "partner_composition": "olanzapine", "partner_class": "NEURO", "confusability": 0.95, "tier": "Critical",
         "kind": "similar name"},
        {"stem": "oleanz", "variant": "", "partner": "olvance", "partner_variant": "", "partner_display": "Olvance",
         "partner_composition": "olmesartan", "partner_class": "CARDIAC", "confusability": 0.95, "tier": "Critical",
         "kind": "similar name"}])
    info = pd.DataFrame([
        {"stem": "olvance", "display": "Olvance", "composition": "olmesartan", "therapeutic_class": "CARDIAC",
         "strengths": "20mg|40mg", "forms": "tablet", "primary_use": "hypertension"},
        {"stem": "oleanz", "display": "Oleanz", "composition": "olanzapine", "therapeutic_class": "NEURO",
         "strengths": "5mg|10mg", "forms": "tablet", "primary_use": "schizophrenia"},
        {"stem": "pan", "display": "Pan", "composition": "pantoprazole", "therapeutic_class": "GASTRO",
         "strengths": "40mg", "forms": "tablet", "primary_use": "acidity"},
        {"stem": "ac2", "display": "Ac2", "composition": "aceclofenac", "therapeutic_class": "PAIN",
         "strengths": "", "forms": "tablet", "primary_use": ""}])
    cfg = {"model_alert_min": 0.9, "possible_tiers": ["Critical"], "max_possible_per_medicine": 2}
    return AlertIndex(partners, info, same_name={("ac2", "")}, known={"pan": [("", "gemcal", "", "X01")]}, cfg=cfg)


def test_context_strength_clue_points_both_ways():
    idx = _index()
    w, p = idx.stem_info("olvance"), idx.stem_info("oleanz")
    lw, why = context_likelihood(w, p, "20mg", "tablet", [])
    ls, _ = context_likelihood(p, w, "20mg", "tablet", [])
    assert lw > 0.9 and ls < 0.5
    assert any("20mg" in r for r in why)


def test_pipeline_alerts_same_name_and_disclaimer():
    rep = check_prescription([{"text": "Tab. Olvance 20mg"}, {"text": "Tab. Pan 40mg"}, {"text": "Tab. Ac2"}],
                             _matcher(), _index(), use_known=False)
    by = {r.medicine.stem: r for r in rep.medicines}
    assert [p.stem for p in by["olvance"].partners] == ["oleanz"] and by["olvance"].partners[0].tier == "Critical"
    assert not by["pan"].flagged                       # published pair only shown with use_known=True
    assert by["ac2"].same_name_warning
    assert "confirm with your doctor or pharmacist" in rep.disclaimer
    rep_k = check_prescription([{"text": "Tab. Pan 40mg"}], _matcher(), _index(), use_known=True)
    assert rep_k.medicines[0].partners[0].kind.startswith("published")


def test_typed_names_do_not_invent_a_form():
    rep = check_typed(["Olvance"], _matcher(), _index())
    assert rep.medicines[0].medicine.stem == "olvance" and rep.medicines[0].medicine.form == ""


def _index_many():
    """olvance with 4 model partners (3 Critical, 1 High) and one known pair that is also a model partner."""
    rows = [("oleanz", 0.99, "Critical"), ("olvanz", 0.97, "Critical"), ("olvan", 0.95, "Critical"),
            ("olance", 0.96, "High")]
    partners = pd.DataFrame([{"stem": "olvance", "variant": "", "partner": s, "partner_variant": "",
                              "partner_display": s.title(), "partner_composition": "x", "partner_class": "NEURO",
                              "confusability": c, "tier": tier, "kind": "similar name"} for s, c, tier in rows])
    info = pd.DataFrame([{"stem": "olvance", "display": "Olvance", "composition": "olmesartan",
                          "therapeutic_class": "CARDIAC", "strengths": "20mg", "forms": "tablet", "primary_use": ""}])
    cfg = {"model_alert_min": 0.9, "possible_tiers": ["Critical"], "max_possible_per_medicine": 2}
    return AlertIndex(partners, info, set(), known={"olvance": [("", "olvan", "", "H09")]}, cfg=cfg)


def test_tiered_policy_known_first_then_at_most_two_critical():
    idx = _index_many()
    after = idx.alerts_for("olvance", "", "", "", [], policy="tiered")
    assert [(p.stem, p.alert_type) for p in after] == [("olvan", KNOWN), ("oleanz", POSSIBLE), ("olvanz", POSSIBLE)]
    before = idx.alerts_for("olvance", "", "", "", [], policy="all")
    assert {p.stem for p in before} == {"olvan", "oleanz", "olvanz", "olance"}
    assert idx.alerts_for("olvance", "", "", "", [], use_known=False)[0].stem == "oleanz"


def test_alert_wording_and_uncertain_ties():
    p = _index_many().alerts_for("olvance", "", "", "", [])
    assert p[0].message("Olvance").startswith("Known confusion") and "confirm with your doctor or pharmacist" in p[0].message("Olvance")
    assert p[1].message("Olvance").startswith("Possible confusion") and "model estimate" in p[1].message("Olvance")
    assert verdict(0.5).startswith("Uncertain: both are possible, confirm with your pharmacist")
    for x in p:
        text = x.message("Olvance").lower() + verdict(x.likelihood_written).lower()
        assert not any(w in text for w in ("switch", "stop taking", "substitute"))


def test_known_pair_inside_one_stem_shows_the_other_variant():
    info = pd.DataFrame([{"stem": "telma", "display": "Telma", "composition": "telmisartan",
                          "therapeutic_class": "CARDIAC", "strengths": "", "forms": "tablet", "primary_use": ""}])
    idx = AlertIndex(pd.DataFrame(columns=["stem", "variant", "partner", "partner_variant", "partner_display",
                                           "partner_composition", "partner_class", "confusability", "tier", "kind"]),
                     info, set(), known={"telma": [("am", "telma", "h", "H58"), ("h", "telma", "am", "H58")]},
                     cfg={"model_alert_min": 0.9, "possible_tiers": ["Critical"], "max_possible_per_medicine": 2})
    assert [(p.variant, p.alert_type) for p in idx.alerts_for("telma", "am", "", "", [])] == [("h", KNOWN)]
    assert {p.variant for p in idx.alerts_for("telma", "am h", "", "", [])} == {"h", "am"}


def test_unit_info_uses_variant_composition():
    info = pd.DataFrame([{"stem": "telma", "display": "Telma", "composition": "telmisartan",
                          "therapeutic_class": "CARDIAC", "strengths": "", "forms": "tablet", "primary_use": ""}])
    units = pd.DataFrame([{"stem": "telma", "variant": "h", "composition": "hydrochlorothiazide + telmisartan",
                           "therapeutic_class": "CARDIAC"}])
    idx = AlertIndex(pd.DataFrame(columns=["stem", "variant", "partner", "partner_variant", "partner_display",
                                           "partner_composition", "partner_class", "confusability", "tier", "kind"]),
                     info, set(), known={"telma": [("am", "telma", "h", "H58")]},
                     cfg={"model_alert_min": 0.9, "possible_tiers": ["Critical"], "max_possible_per_medicine": 2},
                     units=units)
    assert idx.unit_info("telma", "h")["composition"] == "hydrochlorothiazide + telmisartan"
    assert idx.unit_info("telma", "h")["display"] == "Telma H"
    assert idx.unit_info("telma", "zz")["composition"] == "telmisartan"      # unknown variant: stem fallback
    p = idx.alerts_for("telma", "am", "", "", [])[0]
    assert (p.display, p.composition) == ("Telma H", "hydrochlorothiazide + telmisartan")


# ---- variant resolution and brand-extension alerts (app revision 2026-10-20) ----

def _ext_index():
    """Pan / Telma / Augmentin / Dolo units as in the A-Z catalogue (Pan-D is listed as 'Pan-D Capsule PR')."""
    units = pd.DataFrame([
        ("pan", "", "pantoprazole", 4), ("pan", "d pr", "domperidone + pantoprazole", 1),
        ("pan", "l sr", "levosulpiride + pantoprazole", 1), ("pan", "md", "pantoprazole", 1),
        ("pan", "hd sr", "domperidone + pantoprazole", 1),
        ("telma", "", "telmisartan", 5), ("telma", "am", "amlodipine + telmisartan", 3),
        ("telma", "h", "hydrochlorothiazide + telmisartan", 4),
        ("augmentin", "", "amoxicillin + clavulanic acid", 4), ("augmentin", "duo", "amoxicillin + clavulanic acid", 3),
        ("dolo", "", "paracetamol", 9), ("dolo", "t", "paracetamol + tramadol", 1)],
        columns=["stem", "variant", "composition", "n_products"]).assign(therapeutic_class="X", primary_use="")
    info = pd.DataFrame([{"stem": s, "display": s.title(), "composition": c, "therapeutic_class": "X",
                          "strengths": "", "forms": "tablet", "primary_use": ""}
                         for s, c in [("pan", "pantoprazole"), ("telma", "telmisartan"),
                                      ("augmentin", "amoxicillin + clavulanic acid"), ("dolo", "paracetamol")]])
    cols = ["stem", "variant", "partner", "partner_variant", "partner_display", "partner_composition",
            "partner_class", "confusability", "tier", "kind"]
    cfg = {"model_alert_min": 0.9, "possible_tiers": ["Critical"], "max_possible_per_medicine": 2,
           "max_extension_siblings": 3}
    return AlertIndex(pd.DataFrame(columns=cols), info, set(), known={}, cfg=cfg, units=units)


def _check(name):
    idx = _ext_index()
    m = BrandMatcher(["pan", "panda", "telma", "augmentin", "dolo"], idx.unit_suffixes())
    return check_typed([name], m, idx, extensions=True).medicines[0]


def test_variant_kept_for_all_written_forms_of_pan_d():
    for t in ["Pan D", "Pan-D", "PAN-D", "PanD", "Tab. Pan D 40", "Pan D capsule", "Pan D PR"]:
        r = _check(t)
        assert (r.medicine.stem, r.medicine.variant) == ("pan", "d pr"), t
        assert r.composition == "domperidone + pantoprazole", t
    assert _check("Pan D capsule").medicine.form == "capsule"


def test_composition_is_that_of_the_exact_unit():
    assert _check("Pan 40").composition == "pantoprazole"
    assert _check("Telma AM").composition == "amlodipine + telmisartan"
    assert _check("Telma H").composition == "hydrochlorothiazide + telmisartan"
    r = _check("Augmentin 625 Duo")
    assert (r.medicine.variant, r.medicine.strength, r.composition) == ("duo", "625", "amoxicillin + clavulanic acid")
    r = _check("Dolo 650")
    assert (r.medicine.variant, r.medicine.strength, r.composition) == ("", "650", "paracetamol")


def test_unknown_variant_is_reported_not_guessed():
    r = _check("Pan Q")
    assert r.variant_status == "not found" and r.composition == ""
    assert r.not_found_note.startswith("Pan Q was not found in our data, which is from 2022") and "closest:" in r.not_found_note


def test_brand_extension_alerts_both_directions():
    pan_d = _check("Pan D")
    ext = [p for p in pan_d.partners if p.alert_type == EXTENSION]
    assert ext[0].display == "Pan" and ext[0].composition == "pantoprazole"
    assert ext[0].note and ext[0].tier == ""            # same class, no high-alert drug: a soft note
    assert ext[0].message("Pan D").startswith("Check the suffix")
    assert "confirm with your doctor or pharmacist" in ext[0].message("Pan D")
    pan = _check("Pan")                       # Pan alone shows its relatives with other drugs
    shown = [p.variant for p in pan.partners if p.alert_type == EXTENSION]
    assert shown[0] == "d pr" and "l sr" in shown
    assert "md" not in shown                  # same composition as Pan: not an extension alert
    assert len({p.composition for p in pan.partners}) == len(pan.partners)   # one per composition


def test_no_extension_alert_when_siblings_share_the_composition():
    assert not [p for p in _check("Augmentin 625 Duo").partners if p.alert_type == EXTENSION]
    assert [p.variant for p in _check("Dolo 650").partners] == ["t"]


def test_extensions_off_by_default_for_the_phase5_policies():
    idx = _ext_index()
    assert idx.alerts_for("pan", "d pr", "", "", []) == []


def test_possible_confusion_with_same_ingredient_is_not_called_a_different_medicine():
    p = _index_many().alerts_for("olvance", "", "", "", [])[1]       # partner composition 'x'
    assert "a different medicine" in p.message("Olvance", "olmesartan")
    assert "same ingredient" in p.message("Olvance", "x") and "different medicine" not in p.message("Olvance", "x")


# ---- alert fatigue: brand extensions as notes unless escalated (team decision 2026-10-21) ----

def test_extension_notes_are_not_counted_as_warnings():
    r = _check("Pan D")
    assert r.partners and r.notes == r.partners and r.warnings == []
    assert not r.flagged                                  # "medicines with a warning" leaves it out


def test_extension_escalated_for_high_alert_drug_or_other_class():
    own = {"class": "PAIN ANALGESICS", "high_alert": ""}
    assert "high-alert" in extension_escalation(own, {"class": "PAIN ANALGESICS", "high_alert": "opioids"}, "Dolo", "Dolo T")
    assert "high-alert" in extension_escalation({"class": "X", "high_alert": "opioids"}, {"class": "X", "high_alert": ""})
    assert "different types of medicine" in extension_escalation(own, {"class": "NEURO CNS", "high_alert": ""})
    assert extension_escalation(own, {"class": "PAIN ANALGESICS", "high_alert": ""}) == ""
    assert extension_escalation(own, {"class": "", "high_alert": ""}) == ""          # class unknown: note
    both = {"class": "ANTI DIABETIC", "high_alert": "insulin"}
    assert extension_escalation(both, dict(both)) == ""                              # same high-alert drug on both


def test_different_company_label_is_wording_only():
    a, b = {"manufacturer": "Cipla Ltd"}, {"manufacturer": "Sun Pharma"}
    assert different_company(a, b) and not different_company(a, dict(a))
    assert not different_company(a, {"manufacturer": ""})                           # unknown: not relabelled
    p = Partner(stem="krozone", variant="s", display="Krozone S", composition="cefoperazone + sulbactam",
                therapeutic_class="ANTI INFECTIVES", confusability=float("nan"), tier="", kind="brand extension",
                alert_type=EXTENSION, escalation="The two products are different types of medicine.",
                different_company=True)
    msg = p.message("Krozone")
    assert "different company" in msg and "doctor or pharmacist" in msg and p.is_warning
    p.note, p.escalation = True, ""                                                  # soft note, same logic
    msg = p.message("Krozone")
    assert msg.startswith("A medicine with a similar name, Krozone S, is made by a different company")
    assert "manufacturer" in msg and "doctor or pharmacist" in msg and not p.is_warning


def test_escalated_extension_is_a_warning_in_the_report():
    idx = _ext_index()
    idx.units.loc[("dolo", "t"), "high_alert"] = "opioids"
    idx.units.loc[[k for k in idx.units.index if k != ("dolo", "t")], "high_alert"] = ""
    m = BrandMatcher(["pan", "panda", "telma", "augmentin", "dolo"], idx.unit_suffixes())
    r = check_typed(["Dolo 650"], m, idx, extensions=True).medicines[0]
    (p,) = r.partners
    assert not p.note and r.warnings == [p] and r.flagged
    assert "contains a high-alert medicine" in p.message("Dolo") and "confirm with your doctor or pharmacist" in p.message("Dolo")


def test_same_drug_different_strength_wording():
    assert fmt_strengths({"10mg", "5mg"}) == "5/10 mg"
    assert fmt_strengths({"1mg"}) == "1 mg" and fmt_strengths(set()) == ""
    assert dose_note({"1mg"}, {"5mg", "10mg"}, True) == ("Same drug, different strength (1 mg vs 5/10 mg). High-alert "
                                                         "medicine: a strength mix-up can cause serious harm.")
    assert dose_note({"1mg"}, {"1mg"}, False) == "Same drug, different strength."


# ---------------------------------------------------------------- version 2 line rules (general patterns)
def _v2():
    return BrandMatcher(["ketohalts", "veltam", "ismet", "lantus", "pan", "ecosprin", "reclide", "pantocid",
                         "telma", "folvite", "glycomet", "choltran", "kerendia", "istamet", "timing"])


def _stems(m, text):
    return [(x.stem, x.variant, x.strength, x.form) for x in m.match_segments([{"text": text}])]


def test_v2_form_word_after_name():
    assert _stems(_v2(), "KETOHALTS DS TAB") == [("ketohalts", "ds", "", "tablet")]
    assert _stems(_v2(), "VELTAM PLUS TABLET")[0][:2] == ("veltam", "plus")


def test_v2_joined_form_word():
    assert clean_line("TAB.ISMET P") == "TAB ISMET P"
    assert _stems(_v2(), "INJ.LANTUS 100") == [("lantus", "", "100", "injection")]
    assert _stems(_v2(), "TAB,PAN 40 MG")[0][0] == "pan"


def test_v2_glued_list_number():
    assert clean_line("6)VELTAM PLUS TABLET") == "VELTAM PLUS TABLET"
    assert clean_line(")TAB.PAN 40 MG") == "TAB PAN 40 MG"
    assert clean_line("3)GLYCOMET SR 500MG") == "GLYCOMET SR 500MG"
    assert clean_line("5NICARDIA RETARD") == "NICARDIA RETARD"


def test_v2_single_letter_form():
    assert _stems(_v2(), "T Ecosprin 75mg") == [("ecosprin", "", "75mg", "tablet")]
    assert _stems(_v2(), "C. Pan 40 mg")[0][3] == "capsule"


def test_v2_digit_lookalikes_in_strengths():
    assert clean_line("KERENDIA TAB 2OMG") == "KERENDIA TAB 20MG"
    assert clean_line("RECLIDE BOMG") == "RECLIDE 80MG"
    assert clean_line("ISTAMET S0/500") == "ISTAMET 50/500"
    assert clean_line("1O") == "10"
    # names and words are left alone
    assert clean_line("Vitamin B12 SOS") == "Vitamin B12 SOS"
    assert clean_line("BOLO ISMO") == "BOLO ISMO"
    assert clean_line("Tab. Lobg") == "Tab. Lobg" and clean_line("Amo soomg") == "Amo soomg"


def test_v2_bare_number_strength():
    assert _stems(_v2(), "PANTOCID 40") == [("pantocid", "", "40", "")]
    assert _stems(_v2(), "TELMA AM 40 + 5")[0][:2] == ("telma", "am")
    assert _stems(_v2(), "Qty 90") == []
    assert _stems(_v2(), "TIMING-75122") == [] and _stems(_v2(), "Pantocid 2507002") == []   # IDs, not strengths


def test_v2_bracketed_composition_cut():
    assert _stems(_v2(), "TAB FOLVITE (FOLIC ACID 5 MG)") == [("folvite", "", "", "tablet")]


def test_v2_header_words_skipped():
    # 'timing' is in the toy catalogue on purpose: header/column words are never medicine lines
    assert _stems(_v2(), "Timing : 1 (tab) after food 10 mg") == []
    assert _stems(_v2(), "Composition : Pioglitazone 15 MG") == []


# ---------------------------------------------------------------- app improvements 2026-10-25
# (not-found medicines, printed composition lines, composition check; off in the Phase 5/6 evaluations)
def _app_index():
    units = pd.DataFrame([
        ("tolvagen", "", "tolvaptan", "Treatment of Low levels of sodium in the blood"),
        ("setam", "", "piracetam", ""),
        ("renerve", "", "methylcobalamin", ""), ("renerve", "plus", "methylcobalamin + vitamin b6", ""),
        ("stugeron", "", "cinnarizine", "Treatment of Motion sickness"),
        ("stugeron", "forte", "cinnarizine", "Treatment of Motion sickness"), ("rabicip", "", "rabeprazole", ""),
        ("pan", "", "pantoprazole", ""), ("dolo", "", "paracetamol", ""),
        ("neurobion", "forte", "vitamin b1 + vitamin b12 + vitamin b6", ""),
        ("alfadol", "", "alpha lipoic acid + chromium picolinate + folic acid", "")],
        columns=["stem", "variant", "composition", "primary_use"]).assign(therapeutic_class="X", n_products=1)
    info = units.drop_duplicates("stem").assign(display=lambda d: d.stem.str.title(), strengths="", forms="tablet")
    cols = ["stem", "variant", "partner", "partner_variant", "partner_display", "partner_composition",
            "partner_class", "confusability", "tier", "kind"]
    cfg = {"model_alert_min": 0.9, "possible_tiers": ["Critical"], "max_possible_per_medicine": 2,
           "max_extension_siblings": 3}
    return AlertIndex(pd.DataFrame(columns=cols), info, set(), known={}, cfg=cfg, units=units)


def _app_check(lines):
    idx = _app_index()
    m = BrandMatcher(sorted(set(idx.units.index.get_level_values("stem"))), idx.unit_suffixes(), idx.stem_ingredients(), app_rules=True)
    return check_prescription([{"text": t} for t in lines], m, idx, extensions=True, compositions=True).medicines


def test_printed_brand_name_without_form_strength_or_dosing():
    from dawasafe.rx.match import printed_name as brand_as_printed
    assert brand_as_printed("1) TAB. TOLAGEN 4MG 1-0-0 x 5 days") == "Tolagen"
    assert brand_as_printed("TAB. SPETAM PLUS 1-0-1") == "Spetam PLUS"
    assert brand_as_printed("Pantocid 40") == "Pantocid"


def test_not_found_brand_is_a_lookalike_warning_not_the_closest_medicine():
    r = _app_check(["TAB. TOLAGEN 4MG 1-0-0"])[0]
    assert not r.found and r.medicine.stem == "tolvagen"
    assert r.lookalike_message == ("A medicine with a similar name, Tolvagen (tolvaptan, used for low levels of sodium "
                                   "in the blood), exists. Check that your strip says Tolagen; if unsure, confirm "
                                   "with your pharmacist.")
    assert r.composition_note == ""
    ok = _app_check(["TAB. STUGERON"])[0]
    assert ok.found and ok.lookalike_message == "" and ok.composition == "cinnarizine"


def test_nested_not_found_gives_one_message_about_a_real_product():
    # Spetam plus -> stem Setam (similar spelling) -> 'Setam PLUS' is not a catalogue product either
    r = _app_check(["TAB. SPETAM PLUS 1-0-1"])[0]
    assert not r.found and r.composition == "" and len(r.lookalikes) == 1
    assert r.lookalike_message == ("A medicine with a similar name, Setam (piracetam), exists. Check that your strip "
                                   "says Spetam PLUS; if unsure, confirm with your pharmacist.")
    assert "Not listed" not in r.lookalike_message and "PLUS" not in r.lookalikes[0]["display"]


def test_composition_lines_are_attached_to_the_medicine_above():
    meds = _app_check(["1) TAB. RENERVE PLUS 1-0-0", "ALPHA LIPOIC ACID 200 MG + CHROMIUM",
                       "PICOLINATE 200 MCG + FOLIC ACID 1.5 MG +", "METHYLCOBALAMIN 1500 MCG",
                       "2) TAB. STUGERON 1-0-1", "CINNARIZINE (75 MG)", "3) TAB. DOLO 650"])
    assert [m.medicine.stem for m in meds] == ["renerve", "stugeron", "dolo"]       # no ingredient as a medicine
    ren = meds[0].medicine
    assert ren.printed_ingredients == ["alpha lipoic acid", "chromium picolinate", "folic acid", "methylcobalamin"]
    assert meds[1].medicine.printed_ingredients == ["cinnarizine"]
    assert meds[2].medicine.composition_text == ""


def test_generic_medicine_lines_are_not_taken_as_compositions():
    # a single unbracketed ingredient that is not in the brand above stays a medicine line;
    # a list number or form word always starts a medicine line
    idx = _app_index()
    m = BrandMatcher(["pan", "dolo", "paracetamol"], idx.unit_suffixes(), idx.stem_ingredients(), app_rules=True)
    segs = [{"text": t} for t in ["Tab. Pan 40", "Paracetamol 650 mg", "2) Tab. Dolo 650", "Tab. Pan 40",
                                  "PANTOPRAZOLE 40 MG"]]
    assert m.composition_lines(segs) == {4: 3}
    assert [x.stem for x in m.match_segments(segs, compositions=True)] == ["pan", "paracetamol", "dolo", "pan"]
    # off by default: the evaluation scripts keep their reported rules
    assert all(x.composition_text == "" for x in m.match_segments(segs))


def test_composition_check_notes_only_a_clear_difference():
    from dawasafe.rx.printed_composition import differs
    ren = _app_check(["TAB. RENERVE PLUS", "ALPHA LIPOIC ACID 200 MG + METHYLCOBALAMIN 1500 MCG"])[0]
    assert ren.composition_note == ("The composition printed on your prescription differs from our data (2022), which "
                                    "lists methylcobalamin + vitamin b6. The product may have changed; confirm with "
                                    "your pharmacist.")
    # same ingredients, other spelling or order: no note
    assert _app_check(["TAB. RENERVE PLUS", "PYRIDOXINE 3 MG + METHYLCOBALAMIN 1500 MCG"])[0].composition_note == ""
    assert _app_check(["TAB. STUGERON", "CINNARIZINE (25 MG)"])[0].composition_note == ""
    assert not differs(["vitamin b12", "thiamine", "pyridoxine"], [], "vitamin b1 + vitamin b12 + vitamin b6")
    # a part we cannot read never causes a note by itself; a recognised extra ingredient does
    assert not differs(["methylcobalamin"], ["xqzv"], "methylcobalamin + vitamin b6")
    assert differs(["methylcobalamin", "pregabalin"], ["xqzv"], "methylcobalamin + vitamin b6")


def test_composition_line_with_ocr_errors_matches_the_brand_above():
    # PaddleOCR on a real printout read "CINNARIZINE (75 MG)" under Stugeron Forte as "CONNARITINE(75 MG)"
    for misread in ["CONNARITINE(75 MG)", "CINNARlZlNE (75 MG)", "C1NNARIZINE 75 MG", "CLNNARIZINE(75MG)",
                    "CINNARIZLNE (75 MG)"]:
        meds = _app_check(["2) TAB. STUGERON FORTE 1-0-1", misread, "3) TAB. DOLO 650"])
        assert [(m.medicine.stem, m.medicine.variant) for m in meds] == [("stugeron", "forte"), ("dolo", "")], misread
        assert meds[0].medicine.printed_ingredients == ["cinnarizine"], misread
        assert meds[0].composition_note == "", misread             # same ingredient: no "differs" note


def test_ocr_tolerant_match_never_swallows_a_different_medicine():
    from dawasafe.rx.printed_composition import own_match
    assert own_match("connaritine", {"cinnarizine"}) == "cinnarizine"
    assert own_match("rabeprazole", {"pantoprazole"}) == "" and own_match("paracetamol", {"cinnarizine"}) == ""
    idx = _app_index()
    m = BrandMatcher(["pan", "stugeron", "paracetamol", "rabeprazole", "connaritine"], idx.unit_suffixes(),
                     idx.stem_ingredients())
    # a real different medicine after a brand stays a separate medicine line
    segs = [{"text": t} for t in ["Tab. Pan 40", "RABEPRAZOLE 20 MG", "Tab. Stugeron", "Paracetamol 650 mg"]]
    assert m.composition_lines(segs) == {}
    assert [x.stem for x in m.match_segments(segs, compositions=True)] == ["pan", "rabeprazole", "stugeron",
                                                                           "paracetamol"]
    # only against the brand matched on the line above: under an unrecognised brand nothing is attached
    segs = [{"text": t} for t in ["Tab. Qzxwv 10mg", "CONNARITINE(75 MG)"]]
    assert m.composition_lines(segs) == {}


def _rows(rows):
    """OCR-like segments with boxes, in the order PaddleOCR returns a table: row by row, cells mixed.
    ``rows``: [(x1, y1, text), ...]; each box is 24 px high and 9 px per character wide."""
    return [{"text": t, "box": [x, y, x + 9 * len(t), y + 24]} for x, y, t in rows]


def test_composition_line_found_by_position_when_table_cells_come_in_between():
    # the re-test photo (2026-10-25): dose, timing and duration cells of the same row are read between
    # the brand and the line printed under it, and a cell of the row can come first
    segs = _rows([(330, 98, "1-0-1"), (40, 100, "2) TAB. STUGERON FORTE"), (430, 99, "After food"),
                  (560, 101, "5 Days"), (680, 100, "10"), (44, 126, "CONNARITINE(75 MG)"),
                  (330, 160, "0-0-1"), (40, 162, "3) TAB. DOLO 650"), (430, 161, "After food")])
    meds = _app_check_segments(segs)
    assert [(m.medicine.stem, m.medicine.variant) for m in meds] == [("stugeron", "forte"), ("dolo", "")]
    assert meds[0].medicine.printed_ingredients == ["cinnarizine"]


def test_dosing_cells_and_other_columns_are_never_attached():
    idx = _app_index()
    m = BrandMatcher(["stugeron", "dolo", "paracetamol"], idx.unit_suffixes(), idx.stem_ingredients(), app_rules=True)
    segs = _rows([(40, 100, "TAB. STUGERON"), (44, 126, "CINNARIZINE (75 MG)"), (44, 152, "1-0-0"),
                  (330, 128, "(25 MG)"),                      # another column: no horizontal overlap
                  (40, 180, "Paracetamol 650 mg")])           # a real different medicine below
    assert m.composition_lines(segs) == {1: 0}


def test_misspelled_composition_label_is_a_composition_line():
    from dawasafe.rx.match import composition_label
    for t, rest in [("Composition : Cinnarizine 25 MG", "Cinnarizine 25 MG"), ("Composiion: Cinnarizine", "Cinnarizine"),
                    ("COMPOSiON:CINNARIZINE 25MG", "CINNARIZINE 25MG"), ("CompositionCinnarizine", "Cinnarizine"),
                    ("GOMPOSItION CINNARIZINE", "CINNARIZINE")]:
        assert t[composition_label(t):] == rest, t
    for t in ["Composite tablet", "Compro 10", "CONNARITINE(75 MG)", "Cinnarizine 25 MG"]:
        assert composition_label(t) == 0, t
    meds = _app_check(["TAB. STUGERON", "Composiion: Cinnarizlne 25 MG", "TAB. DOLO 650"])
    assert [m.medicine.stem for m in meds] == ["stugeron", "dolo"]
    assert meds[0].medicine.printed_ingredients == ["cinnarizine"]


def test_partly_read_composition_is_not_called_different():
    # OCR read only one of two ingredients: fewer printed ingredients is not a difference
    from dawasafe.rx.printed_composition import differs
    assert not differs(["halobetasol"], [], "halobetasol + salicylic acid")
    assert _app_check(["TAB. RENERVE PLUS", "(METHYLCOBALAMIN 1500 MCG)"])[0].composition_note == ""


def _app_check_segments(segs):
    idx = _app_index()
    m = BrandMatcher(sorted(set(idx.units.index.get_level_values("stem"))), idx.unit_suffixes(), idx.stem_ingredients(), app_rules=True)
    return check_prescription(segs, m, idx, extensions=True, compositions=True).medicines


def test_list_markers_are_removed_before_matching():
    from dawasafe.rx.match import strip_list_marker
    for t, rest in [("i) TAB, PRAZINDIA 2,5MG", "TAB, PRAZINDIA 2,5MG"), ("(ii) TAB. PAN 40", "TAB. PAN 40"),
                    ("iv. Tab Dolo 650", "Tab Dolo 650"), ("a) TAB. TELMA 40", "TAB. TELMA 40"),
                    ("c) Pan 40", "Pan 40"), ("x)Stugeron", "Stugeron")]:
        assert strip_list_marker(t) == rest, t
    for t in ["C. Pan 40 mg", "T Ecosprin 75mg", "Tab. Ivabrad 5mg", "Ivabrad 5mg", "Dolo 650"]:
        assert strip_list_marker(t) == t, t
    idx = _app_index()
    m = BrandMatcher(["i", "imitab", "pan", "dolo", "telma", "ica"], idx.unit_suffixes(), app_rules=True)
    assert [x.stem for x in m.match_segments([{"text": "ii) TAB. PAN 40"}])] == ["pan"]
    assert [x.stem for x in m.match_segments([{"text": "(i) Cap. Pan D"}])] == ["pan"]
    assert [x.stem for x in m.match_segments([{"text": "iv. Tab Dolo 650"}])] == ["dolo"]
    assert [x.stem for x in m.match_segments([{"text": "a) TAB. TELMA 40"}])] == ["telma"]
    # off by default: the evaluation scripts keep their reported rules
    assert [x.stem for x in BrandMatcher(["i", "imitab", "pan"]).match_segments([{"text": "ii) TAB. PAN 40"}])] == ["imitab"]


def test_short_brand_names_match_only_a_line_that_is_just_that_brand():
    from dawasafe.rx.match import short_brand_ok
    m = BrandMatcher(["i", "ab", "abphylline", "prazindia"], app_rules=True)
    assert m.match_segments([{"text": "i) TAB, PRAZINDIA 2,5MG"}])[0].stem == "prazindia"
    assert m.match_segments([{"text": "I TAB, PRAZNDA 2,5MG"}]) == []       # 'i' plus other words: not the brand 'I'
    assert [x.stem for x in m.match_segments([{"text": "Tab. AB 10mg 1-0-1"}])] == ["ab"]
    assert [x.stem for x in m.match_segments([{"text": "Tab. AB Phylline 100"}])] == ["abphylline"]
    assert short_brand_ok("TAB. AB 10MG", "ab") and not short_brand_ok("TAB. AB XYZ 10MG", "ab")
    assert short_brand_ok("Tab. Telma 40 xyz", "telma")                     # longer names: always
    # numbers after a short brand are strengths, not other words (synthetic pages: real catalogue names)
    for t, stem in [("Tab. A 3 100 mg/500 mg", "a"), ("Tab. XL 80 4 mg/10 mg", "xl"), ("Susp. C 37 250mg/5ml", "c")]:
        assert short_brand_ok(t, stem), t
    assert not short_brand_ok("CAPSULES I FOR U10", "i")


def test_bill_quantity_prefix_is_stripped():
    from dawasafe.rx.match import is_quantity_cell, strip_quantity
    for t, rest in [("15xTAB NEBICARD H", "TAB NEBICARD H"), ("10 x CAP BECOZINC", "CAP BECOZINC"),
                    ("2 STRIP DOLO 650", "DOLO 650"), ("1X30 CA BUDAMATE 200", "BUDAMATE 200"),
                    ("1x3O CA SALBAIR I", "SALBAIR I"), ("1SxTAB JALRA 50", "TAB JALRA 50"),   # OCR digit look-alikes
                    ("10 NOS PAN 40", "PAN 40")]:
        assert strip_quantity(t) == (rest, True), t
    for t in ["15xTAB", "3OXTAB", "1.5xTAB", "1OxCAP", "2 STRIP", "10 NOS"]:
        assert is_quantity_cell(t), t
    assert not is_quantity_cell("15xTAB NEBICARD H")


def test_strength_and_list_numbers_are_not_quantities():
    from dawasafe.rx.match import strip_quantity
    for t in ["PAN 40", "500 MG", "Tab. Pan 40", "650 Dolo", "4 MG-2 ML", "1-0-1", "10. TAB DOLO", "6 Ecosprin 75",
              "3 XYLOCAINE", "2 Xykaa 500mg", "Dolo 650 x 10 days"]:
        assert strip_quantity(t) == (t, False), t
    assert strip_quantity("2 x 500 mg Augmentin") == ("500 mg Augmentin", True)   # 500 mg stays a strength


def test_bill_rows_with_quantity_are_matched_with_app_rules_only():
    m = BrandMatcher(["nebicard", "budamate", "jalra", "dolo", "pan", "days"], app_rules=True)
    assert [(x.stem, x.variant, x.form) for x in m.match_segments([{"text": "15xTAB NEBICARD H"}])] == \
        [("nebicard", "h", "tablet")]
    assert [x.stem for x in m.match_segments([{"text": "1X30 CA BUDAMATE 200 TRANS"}])] == ["budamate"]
    assert [x.stem for x in m.match_segments([{"text": "1 x 10 days"}])] == []          # duration, not an item
    off = BrandMatcher(["nebicard", "budamate"])
    assert off.match_segments([{"text": "1X30 CA BUDAMATE 200 TRANS"}]) == []         # evaluation rules unchanged


def test_quantity_cell_is_joined_to_the_product_in_the_same_row():
    from dawasafe.rx.match import join_quantity_cells
    m = BrandMatcher(["nebicard", "stamlo", "remylin"], app_rules=True)
    segs = [{"text": "15xTAB", "box": [10, 100, 60, 120]}, {"text": "NEBICARD H", "box": [80, 98, 200, 121]},
            {"text": "TOR", "box": [300, 100, 330, 120]},
            {"text": "3OXTAB", "box": [10, 130, 60, 150]}, {"text": "STAMLO 5 MG", "box": [80, 129, 200, 151]}]
    assert [(x.stem, x.form) for x in m.match_segments(segs)] == [("nebicard", "tablet"), ("stamlo", "tablet")]
    assert segs[0]["text"] == "15xTAB"                                               # input not changed
    # typed / no boxes: the next line; a quantity cell is never joined to another quantity cell
    assert [x.stem for x in m.match_segments([{"text": "15xTAB"}, {"text": "REMYLIN D"}])] == ["remylin"]
    assert join_quantity_cells([{"text": "15xTAB"}, {"text": "2 STRIP"}])[0]["text"] == "15xTAB"
    # a cell in another row is not joined
    far = [{"text": "15xTAB", "box": [10, 100, 60, 120]}, {"text": "NEBICARD H", "box": [80, 160, 200, 181]}]
    assert m.match_segments(far) == []
