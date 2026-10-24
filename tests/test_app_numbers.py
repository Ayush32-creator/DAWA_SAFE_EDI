"""The numbers the app shows must equal the reported results (results/, results/paper/).

The app reads only app/artifacts/ (scripts/phase7_export_app_data.py). These tests compare those files,
and the numbers the app computes from them, with the results files and the paper text, so that a
stale export (data_issues row 53) or a change in the results that is not re-exported fails the tests.
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "app" / "artifacts"
RES = ROOT / "results"
pytestmark = pytest.mark.skipif(not (ART / "manifest.json").exists(), reason="app artifacts not exported")

sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(scope="module")
def loaders():
    import loaders as ld  # noqa: PLC0415  (the app's own loader functions)
    return ld


@pytest.fixture(scope="module")
def summary():
    return (RES / "paper" / "results_summary.md").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def methods():
    return (RES / "paper" / "methods_notes.md").read_text(encoding="utf-8")


def test_exported_audit_tables_are_the_results_files():
    for f in sorted((ART / "audit_tables").iterdir()):
        assert f.read_bytes() == (RES / f.name).read_bytes(), f"{f.name} differs from results/ (re-export the app data)"


def test_headline_numbers_equal_the_results_files(loaders):
    h = loaders.headline()
    tc = pd.read_csv(RES / "rq1_tier_counts.csv", index_col=0)["strict cut-off 0.9"]
    assert h["tiers"] == {t: int(tc[t]) for t in ("Critical", "High", "Moderate")}
    assert h["strict_pairs"] == int(tc[["Critical", "High", "Moderate"]].sum())
    assert h["critical"] == int(tc["Critical"])
    ext = json.loads((RES / "phase2_extension_audit.json").read_text(encoding="utf-8"))
    assert h["extension_stems"] == ext["same_manufacturer_stems"]
    assert h["ext_sample"] == (ext["sample_confirmed"], ext["sample_size"])
    same = pd.read_csv(RES / "rq4_same_name_brands.csv")
    assert h["same_name"] == len(same)
    assert h["same_name_non_generic"] == int((~same.generic_named.astype(bool)).sum())


def test_headline_numbers_are_the_ones_in_the_paper_text(loaders, summary):
    h = loaders.headline()
    for n in (h["strict_pairs"], h["critical"], h["extension_stems"], h["same_name"]):
        assert f"**{n:,}**" in summary, n
    a, n = h["ext_sample"]
    assert f"{a}/{n} confirmed" in summary
    audit = (RES / "audit_report.md").read_text(encoding="utf-8")
    assert f"{h['same_name_non_generic']:,} excluding generic-named" in audit
    tiers = (RES / "paper" / "tables" / "tab_rq1_tiers.tex").read_text(encoding="utf-8")
    for t, v in h["tiers"].items():
        assert re.search(rf"^{t} & [\d,]+ & {v:,} &", tiers, re.M), (t, v)


def test_pair_table_matches_the_headline_tiers(loaders):
    """The Explore "Find pairs" table and the home charts are computed from audit_pairs.parquet."""
    h = loaders.headline()
    p = loaders.audit_pairs()
    assert len(p) == h["strict_pairs"] == loaders.manifest()["audit_pairs"]
    counts = p.tier.astype(str).value_counts().to_dict()
    assert {t: counts.get(t, 0) for t in h["tiers"]} == h["tiers"]
    assert set(counts) <= set(h["tiers"])                       # different compositions only: no Low pairs
    assert int(loaders.strict_type_counts().to_numpy().sum()) == h["strict_pairs"]
    assert (p.confusability >= loaders.manifest()["strict_cutoff"]).all()


def test_data_counts_in_the_app_text_equal_the_methods_notes(loaders, methods):
    m = loaders.manifest()
    assert f"{m['products']:,} products" in methods
    assert f"**{m['brand_stems']:,} brand stems**" in methods
    data_tab = (RES / "paper" / "tables" / "tab_data.tex").read_text(encoding="utf-8")
    assert f"{m['products']:,}" in data_tab and f"{m['brand_stems']:,}" in data_tab
    n_feat = len(loaders.scorer()[1])
    assert f"{n_feat} features per pair" in methods


def test_model_threshold_shown_equals_the_reported_one(loaders, summary):
    thr = loaders.scorer()[2]
    assert f"{thr:.3f}" in summary                              # 0.342 in the results summary
    sc = json.loads((ROOT / "models" / "phase4_audit_scorers.json").read_text(encoding="utf-8"))["main"] \
        if (ROOT / "models" / "phase4_audit_scorers.json").exists() else None
    if sc:
        assert sc["threshold"] == thr


def test_class_and_type_tables_are_the_paper_tables(summary):
    cls = pd.read_csv(RES / "rq1_by_therapeutic_class.csv").set_index("class")["total"]
    for name in ("ANTI INFECTIVES", "GASTRO INTESTINAL", "PAIN ANALGESICS"):
        assert f"{int(cls[name]):,}" in summary, name
    types = pd.read_csv(RES / "rq4_confusion_types.csv")
    tex = (RES / "paper" / "tables" / "tab_rq4_types.tex").read_text(encoding="utf-8")
    for n in types["candidate pairs"]:
        assert f"{int(n):,}" in tex, n
