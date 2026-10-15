"""Tests for the ISMP high-alert item parser (no PDF needed)."""
from dawasafe.data.ismp_high_alert import _logical_lines, parse_item


def test_parse_item_examples_and_qualifier():
    r = parse_item("sulfonylurea hypoglycemics, oral (e.g., glimepiride, glipiZIDE, glyBURIDE, TOLBUTamide)")
    assert r["item"] == "sulfonylurea hypoglycemics"
    assert r["qualifier"] == "oral"
    assert r["examples"] == "glimepiride; glipizide; glyburide; tolbutamide"


def test_parse_item_routes_are_not_examples():
    r = parse_item("opioids, all routes of administration (e.g., oral, sublingual, parenteral, transdermal)")
    assert r["item"] == "opioids"
    assert r["examples"] == ""
    assert "sublingual" in r["qualifier"]


def test_parse_item_footnote_and_including():
    assert parse_item("insulin U-500 (special emphasis*)")["item"] == "insulin u-500"
    assert parse_item("antithrombotic agents, including:")["item"] == "antithrombotic agents"


def test_logical_lines_joins_wrapped_brackets():
    lines = ["liposomal forms of drugs (e.g., liposomal amphotericin B) and conventional counterparts (e.g., amphotericin ",
             "B deoxycholate)", "\t", "cardioplegic solutions"]
    out = _logical_lines(lines)
    assert len(out) == 2
    assert out[0].endswith("amphotericin B deoxycholate)")
