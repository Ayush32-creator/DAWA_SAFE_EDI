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


@pytest.fixture(scope="module")
def app():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=300)
    at.run()
    assert not at.exception, at.exception
    return at


def _all_text(at) -> str:
    parts = [e.value for kind in ("markdown", "caption", "error", "warning", "info", "success")
             for e in getattr(at, kind)]
    return "\n".join(str(p) for p in parts)


def test_app_starts_with_disclaimer_and_four_tabs(app):
    assert [t.label for t in app.tabs] == ["Prescription check", "Strip check", "Regulator mode", "Market dashboard"]
    text = _all_text(app)
    assert "Decision support and research only, not medical advice" in text
    assert "confirm with your doctor or pharmacist" in text.lower()


def test_dashboard_leads_with_strict_count(app):
    labels = {m.label: m.value for m in app.metric}
    assert labels["Confusable pairs (strict)"] == "138,395"
    assert labels["With a high-alert drug"] == "7,760"
    assert labels["Brand extensions, different drugs"] == "27,581"
    assert labels["Same name, unrelated drugs"] == "2,187"


def test_typed_names_show_known_confusion(app):
    app.radio(key="rx_mode").set_value("Type brand names").run()
    app.text_area[0].input("Indozid 250mg\nDolo 650").run()
    next(b for b in app.button if b.label == "Check names").click().run()
    assert not app.exception, app.exception
    text = _all_text(app)
    assert "Known confusion" in text and "Indocid" in text
    assert not any(w in text.lower() for w in ("you should switch", "stop taking", "substitute with"))


def test_regulator_mode_screens_a_proposed_name(app):
    app.text_input[0].input("Olvanse").run()
    next(b for b in app.button if b.label == "Screen name").click().run()
    assert not app.exception, app.exception
    tables = [d.value for d in app.dataframe if "existing_brand" in getattr(d.value, "columns", [])]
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
