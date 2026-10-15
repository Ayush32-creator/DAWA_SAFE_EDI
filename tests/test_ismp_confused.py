"""Tests for the ISMP confused-names parsing helpers (no PDF needed)."""
import pandas as pd

from dawasafe.data.ismp_confused import clean_name, join_cell_text, to_symmetric_pairs


def test_join_cell_text_wraps_and_hyphens():
    assert join_cell_text("Anticoagulant Sodium Citrate \nSolution") == "Anticoagulant Sodium Citrate Solution"
    assert join_cell_text("Betadine (with providone-\niodine)") == "Betadine (with providone-iodine)"
    assert join_cell_text(None) == ""


def test_clean_name_tall_man_lowercased():
    assert clean_name("acetaZOLAMIDE") == ("acetazolamide", "", False)
    assert clean_name("ALPRAZolam") == ("alprazolam", "", False)


def test_clean_name_notes_and_asterisk():
    assert clean_name("Allegra (fexofenadine)") == ("allegra", "fexofenadine", False)
    assert clean_name("Capadex [non-US product]") == ("capadex", "non-us product", False)
    assert clean_name("Blisovi FE 1/20*") == ("blisovi fe 1/20", "", True)
    name, note, _ = clean_name("Zantac (raNITIdine) [no longer marketed in US]")
    assert name == "zantac"
    assert note == "ranitidine; no longer marketed in us"


def test_clean_name_known_typo():
    assert clean_name("pyRIDostigminee")[0] == "pyridostigmine"


def _directed(rows):
    return pd.DataFrame([{"raw_a": a, "raw_b": b, "type_a": "brand", "type_b": "brand", "page": 1}
                         for a, b in rows])


def test_symmetric_pairs_deduplicated():
    out = to_symmetric_pairs(_directed([("Actos", "Actonel"), ("Actonel", "Actos"), ("Advair", "Advicor")]))
    assert len(out) == 2
    row = out[out.name_a == "actonel"].iloc[0]
    assert row.name_b == "actos" and row.symmetric
    assert not out[out.name_a == "advair"].iloc[0].symmetric


def test_symmetric_pairs_keep_note_variants_apart():
    out = to_symmetric_pairs(_directed([("Afrin (oxymetazoline)", "Afrin (saline)"),
                                        ("Afrin (saline)", "Afrin (oxymetazoline)")]))
    assert len(out) == 1
    assert out.iloc[0].same_name_after_clean
    assert {out.iloc[0].note_a, out.iloc[0].note_b} == {"oxymetazoline", "saline"}
