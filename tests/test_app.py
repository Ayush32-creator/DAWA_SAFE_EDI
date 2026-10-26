"""Headless tests of the Streamlit app (Phase 7) with streamlit.testing.AppTest.

They run the real app on app/artifacts/ and are skipped if the artifacts have not been
exported (python scripts/phase7_export_app_data.py). OCR is not exercised here (slow);
the typed-names path uses the same checker as photo uploads.
"""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "app" / "artifacts" / "manifest.json").exists(),
                                reason="app artifacts not exported")


def _app(page: str | None = None):
    """Run the app (Home), optionally switching to ``page`` (a file under app/views/)."""
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=300)
    at.run()
    assert not at.exception, at.exception
    if page:
        at.switch_page(f"views/{page}.py").run()
        assert not at.exception, at.exception
    return at


def _all_text(at) -> str:
    parts = [e.value for kind in ("markdown", "caption", "error", "warning", "info", "success")
             for e in getattr(at, kind)]
    return "\n".join(str(p) for p in parts)


def test_every_page_runs_with_disclaimer_and_no_strip_placeholder():
    for page in (None, "prescription", "regulator", "explore", "about"):
        text = _all_text(_app(page))
        assert "Decision support and research only, not medical advice" in text, page
        assert "confirm with your doctor or pharmacist" in text.lower(), page
        assert "Strip check" not in text or page == "about", page     # only listed as future work


def test_home_numbers_come_from_the_exported_results():
    text = _all_text(_app())
    for n in ("138,373", "9,454", "27,579", "2,186"):      # after the 2026-10-23 high-alert fix
        assert n in text
    assert "Olvance" in text and "Oleanz" in text
    assert "39%" not in text and "137 postgraduate" not in text      # removed until the full reference is given


def test_typed_names_show_all_alert_types_without_switch_wording():
    at = _app("prescription")
    at.text_area(key="rx_text").input("Indozid 250mg\nPan D\nAbolin\nDolo 650").run()
    next(b for b in at.button if b.label == "Check names").click().run()
    assert not at.exception, at.exception
    text = _all_text(at)
    assert "Known confusion" in text and "Indocid" in text
    assert "Check the suffix" in text                 # Pan D: brand-extension note (not a warning)
    # the note is one collapsed line that expands to the safety text and the list (2026-10-26)
    assert '<details class="ds-partner note ds-collapsed">' in text and "with other suffixes" in text
    note = text[text.index('<details class="ds-partner note ds-collapsed">'):]
    note = note[:note.index("</details>")]
    assert "confirm with your doctor or pharmacist" in note and "<li>" in note
    assert "Same name, different medicines" in text
    assert "If this doesn&#x27;t match why you were prescribed it" in text or "If this doesn't match" in text
    assert "domperidone + pantoprazole" in text
    low = text.lower()
    assert not any(w in low for w in ("you should switch", "stop taking", "substitute with", "you should take"))


def test_regulator_mode_screens_a_proposed_name():
    at = _app("regulator")
    at.text_input[0].input("Olvanse").run()
    next(b for b in at.button if b.label == "Screen name").click().run()
    assert not at.exception, at.exception
    tables = [d.value for d in at.dataframe if "existing_brand" in getattr(d.value, "columns", [])]
    assert tables and "Olvance" in set(tables[0]["existing_brand"])


def test_screening_and_reasons_units():
    from dawasafe.models.explain import name_facts
    from dawasafe.risk.screen import base_key, parse_ingredients
    assert parse_ingredients("Olmesartan Medoxomil + Amlodipine") == "amlodipine + olmesartan medoxomil"
    assert base_key("amlodipine + olmesartan medoxomil") == "amlodipine + olmesartan"
    f = name_facts("pionorm", "pionorm g")
    assert f["spelling"] == "both start with 'pionorm'"


def test_reasons_for_brand_extension_and_cross_brand():
    import pandas as pd
    from dawasafe.models.explain import reasons
    contrib = pd.Series({"spelling": 1.5, "sound": 0.5, "indian": 2.0, "handwriting": 0.3, "variant": -1.7})
    ext = reasons("telma am", "telma h", contrib, pd.Series({"hw": 1.0, "same_stem": 1, "suffix_extension": 0}))
    assert ext[0] == "Look-alike spelling: both start with 'telma'."
    assert ext[-1].startswith("Same brand:") and not any("Handwriting" in r for r in ext)
    cross = reasons("itrogesic", "durogesic", contrib, pd.Series({"hw": 0.78, "same_stem": 0, "suffix_extension": 0}))
    assert any("end with 'rogesic'" in r for r in cross) and not any(r.startswith("Same brand") for r in cross)


def test_real_catalogue_variants_and_extension_alerts():
    """A1/A2 on the exported catalogue: the exact unit's composition, brand-extension alerts both ways."""
    import pandas as pd

    from dawasafe.rx.alerts import EXTENSION, load_alert_index
    from dawasafe.rx.match import BrandMatcher
    from dawasafe.rx.pipeline import check_typed
    art = ROOT / "app" / "artifacts"
    idx = load_alert_index(art)
    m = BrandMatcher(pd.read_parquet(art / "rx_stem_info.parquet").stem.astype(str).tolist(), idx.unit_suffixes())

    def one(name):
        return check_typed([name], m, idx, extensions=True).medicines[0]
    for t in ["Pan D", "Pan-D", "PAN-D", "PanD", "Tab. Pan D 40", "Pan D capsule"]:
        r = one(t)
        assert (r.medicine.stem, r.composition) == ("pan", "domperidone + pantoprazole"), t
        assert any(p.alert_type == EXTENSION and p.display == "Pan" for p in r.partners), t
    assert one("Pan 40").composition == "pantoprazole"
    assert any(p.alert_type == EXTENSION and p.variant == "d pr" for p in one("Pan").partners)
    assert one("Telma AM").composition == "amlodipine + telmisartan"
    assert one("Telma H").composition == "hydrochlorothiazide + telmisartan"
    aug = one("Augmentin 625 Duo")
    assert aug.medicine.variant == "duo" and not [p for p in aug.partners if p.alert_type == EXTENSION]
    assert one("Dolo 650").composition == "paracetamol"


def test_inter_font_is_bundled_for_offline_use():
    cfg = (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert "fonts.googleapis.com" not in cfg and "enableStaticServing = true" in cfg
    for f in ("Inter-latin-variable.woff2", "Inter-latin-ext-variable.woff2", "OFL.txt"):
        assert (ROOT / "app" / "static" / "fonts" / f).exists(), f
        if f.endswith(".woff2"):
            assert f"app/static/fonts/{f}" in cfg


def test_medzol_same_drug_wording_and_extension_notes_on_catalogue():
    """Medzol / Midzol (both midazolam): Critical by the high-alert rule, explained as a strength mix-up.
    Pan D: brand extensions only as notes, not counted as a warning."""
    import os
    from dawasafe.rx.alerts import load_alert_index
    from dawasafe.rx.match import BrandMatcher
    from dawasafe.rx.pipeline import check_typed
    art = Path(os.environ.get("DAWASAFE_ARTIFACTS", ROOT / "app" / "artifacts"))
    idx = load_alert_index(art)
    import pandas as pd
    m = BrandMatcher(pd.read_parquet(art / "rx_stem_info.parquet").stem.astype(str).tolist(), idx.unit_suffixes())
    med = check_typed(["Medzol"], m, idx, extensions=True).medicines[0]
    mid = next(p for p in med.partners if p.display == "Midzol")
    assert mid.tier == "Critical"
    assert "Same drug, different strength (1 mg vs 5/10 mg). High-alert medicine: a strength mix-up can cause " \
           "serious harm." in mid.message("Medzol", med.composition)
    pan_d = check_typed(["Pan D"], m, idx, extensions=True).medicines[0]
    assert pan_d.notes and not pan_d.warnings and not pan_d.flagged


def test_names_not_in_the_2022_data_are_reported_as_such():
    at = _app("prescription")
    at.text_area(key="rx_text").input("Dollo 650\nQzxwv Forte 10mg").run()
    next(b for b in at.button if b.label == "Check names").click().run()
    assert not at.exception, at.exception
    text = _all_text(at)
    # near spelling: not found, the similar catalogue name only as a look-alike warning (2026-10-25)
    assert "Dollo" in text and "Not found in our data (2022)" in text
    assert "A medicine with a similar name, Doll" in text and "Check that your strip says Dollo" in text
    # no catalogue brand at all: listed, never silently dropped
    assert "were not found in our data, which is from 2022" in text and "Qzxwv Forte 10mg" in text


def _catalogue():
    import pandas as pd

    from dawasafe.rx.alerts import load_alert_index
    from dawasafe.rx.match import BrandMatcher
    art = ROOT / "app" / "artifacts"
    idx = load_alert_index(art)
    stems = pd.read_parquet(art / "rx_stem_info.parquet").stem.astype(str).tolist()
    return BrandMatcher(stems, idx.unit_suffixes(), idx.stem_ingredients(), app_rules=True), idx


def test_new_real_prescription_patterns_on_the_catalogue():
    """App improvements (2026-10-25), from a bilingual hospital printout tested in the app: not-found brands,
    a not-found brand whose closest name is not a product either, composition lines, the composition check."""
    from dawasafe.rx.pipeline import check_prescription
    m, idx = _catalogue()
    lines = ["1) TAB. TOLAGEN 4MG 1-0-0", "2) TAB. SPETAM PLUS 1-0-1", "3) TAB. RENERVE PLUS 1-0-0",
             "ALPHA LIPOIC ACID 200 MG + CHROMIUM", "PICOLINATE 200 MCG + FOLIC ACID 1.5 MG +",
             "METHYLCOBALAMIN 1500 MCG", "4) TAB. STUGERON 1-0-1", "CINNARIZINE (75 MG)"]
    segs = [{"text": t} for t in lines]
    assert set(m.composition_lines(segs)) == {3, 4, 5, 7}
    tol, spe, ren, stu = check_prescription(segs, m, idx, extensions=True, compositions=True).medicines
    assert not tol.found and tol.lookalike_message.startswith("A medicine with a similar name, Tolvagen (tolvaptan, "
                                                              "used for low levels of sodium")
    assert "Check that your strip says Tolagen; if unsure, confirm with your pharmacist." in tol.lookalike_message
    assert not spe.found and spe.lookalike_message.startswith("A medicine with a similar name, Setam (piracetam)")
    assert ren.found and ren.composition_note.startswith("The composition printed on your prescription differs "
                                                         "from our data (2022), which lists methylcobalamin + vitamin b6.")
    assert stu.found and stu.composition_note == ""
    # the evaluation scripts' default is unchanged: composition lines are not attached there
    assert all(x.composition_text == "" for x in m.match_segments(segs))


def test_not_found_card_shows_no_details_of_the_similar_name():
    at = _app("prescription")
    at.text_area(key="rx_text").input("Tolagen 4mg\nStugeron").run()
    next(b for b in at.button if b.label == "Check names").click().run()
    assert not at.exception, at.exception
    text = _all_text(at)
    assert "Not found in our data (2022)" in text and "A medicine with a similar name, Tolvagen" in text
    tol_card = next(t for t in text.split('<div class="ds-med">') if "Tolagen" in t)
    assert "Contains" not in tol_card and "Not listed in our data" not in tol_card
    assert "Contains" in next(t for t in text.split('<div class="ds-med">') if "Stugeron" in t)


def test_ocr_misread_composition_line_on_the_catalogue():
    """The exact PaddleOCR misread from the re-test photo (2026-10-25) is attached to Stugeron Forte."""
    from dawasafe.rx.pipeline import check_prescription
    m, idx = _catalogue()
    segs = [{"text": t} for t in ["4) TAB. STUGERON FORTE 1-0-1", "CONNARITINE(75 MG)", "5) TAB. DOLO 650"]]
    assert m.composition_lines(segs) == {1: 0}
    stu, dolo = check_prescription(segs, m, idx, extensions=True, compositions=True).medicines
    assert (stu.medicine.stem, stu.medicine.variant) == ("stugeron", "forte")
    assert stu.medicine.printed_ingredients == ["cinnarizine"] and stu.composition_note == ""
    assert dolo.medicine.stem == "dolo"


def test_composition_lines_on_real_ocr_layouts():
    """Row-wise PaddleOCR layout of the re-test photo (2026-10-25): dose/timing cells between the brand and
    "CONNARITINE(75 MG)"; boxes decide which brand a composition line belongs to."""
    from dawasafe.rx.pipeline import check_prescription
    m, idx = _catalogue()
    rows = [(330, 98, "1-0-1"), (40, 100, "4) TAB. STUGERON FORTE"), (430, 99, "After food"), (560, 101, "5 Days"),
            (44, 126, "CONNARITINE(75 MG)"), (330, 160, "1-0-0"), (40, 162, "5) TAB. DOLO 650")]
    segs = [{"text": t, "box": [x, y, x + 9 * len(t), y + 24]} for x, y, t in rows]
    assert m.composition_lines(segs) == {4: 1}
    stu, dolo = check_prescription(segs, m, idx, extensions=True, compositions=True).medicines
    assert (stu.medicine.stem, stu.medicine.variant) == ("stugeron", "forte")
    assert stu.medicine.printed_ingredients == ["cinnarizine"] and dolo.medicine.stem == "dolo"


def test_footer_has_only_the_disclaimer_and_about_has_team_and_credits():
    home = _all_text(_app())
    footer = home[home.index('<div class="ds-footer">'):]
    assert "Student research project, not a medical device" in footer
    assert "Data credits" not in footer and "Ayush Agnihotri" not in footer and "Shudhanshu Singh" not in footer
    about = _all_text(_app("about"))
    for t in ("Team", "Ayush Agnihotri, Varad Bachal, Pankaj Bagul, Sampada Bhange", "Dr. Trupti Ghongade",
              "Vishwakarma Institute of Technology, Pune", "Data credits", "Shudhanshu Singh", "mohneesh7",
              "Medindia (2016)", "Wal (2010)", "Paramathma (2015)", "Neelakantan, Sharma and Kulkarni", "ISMP"):
        assert t in about, t
