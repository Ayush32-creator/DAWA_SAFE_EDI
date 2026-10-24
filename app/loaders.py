"""Cached loading of the app's precomputed files (app/artifacts/, written by
scripts/phase7_export_app_data.py). Nothing here reads data/raw/ or the ISMP files.

Heavy objects are built once per server process (``st.cache_resource``):
the brand matcher, the alert index, the candidate index for regulator mode and the scorer.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from dawasafe.pairs.query import CandidateIndex
from dawasafe.risk.screen import NameScreener
from dawasafe.rx.alerts import load_alert_index
from dawasafe.rx.match import BrandMatcher

ART = Path(os.environ.get("DAWASAFE_ARTIFACTS", Path(__file__).resolve().parent / "artifacts"))


def _json(name: str):
    return json.loads((ART / name).read_text(encoding="utf-8"))


@st.cache_resource(show_spinner="Loading brand catalogue ...")
def stem_info() -> pd.DataFrame:
    return pd.read_parquet(ART / "rx_stem_info.parquet")


@st.cache_resource(show_spinner="Loading brand matcher ...")
def matcher() -> BrandMatcher:
    idx = alert_index()
    return BrandMatcher(stem_info().stem.astype(str).tolist(), idx.unit_suffixes(), idx.stem_ingredients(),
                        app_rules=True)


@st.cache_resource(show_spinner="Loading alert tables ...")
def alert_index():
    return load_alert_index(ART, cfg=_json("rx_alerts.json"))


@st.cache_resource(show_spinner="Loading scorer ...")
def scorer() -> tuple:
    """(LightGBM model, feature list, threshold)."""
    sc = _json("scorer.json")
    return joblib.load(ART / "scorer.joblib"), sc["features"], sc["threshold"]


@st.cache_resource(show_spinner="Building the name index (about 15 s, once) ...")
def screener() -> NameScreener:
    info = stem_info()
    model, feats, thr = scorer()
    return NameScreener(CandidateIndex(info.stem.astype(str).tolist()), info,
                        pd.read_parquet(ART / "stem_profiles.parquet"), model, feats, thr, danger_cfg())


@st.cache_resource
def danger_cfg() -> dict:
    return _json("danger.json")


@st.cache_resource
def manifest() -> dict:
    return _json("manifest.json")


@st.cache_resource(show_spinner="Loading audit tables ...")
def audit_pairs() -> pd.DataFrame:
    return pd.read_parquet(ART / "audit_pairs.parquet")


@st.cache_resource
def audit_table(name: str) -> pd.DataFrame:
    return pd.read_csv(ART / "audit_tables" / name)


@st.cache_resource
def extension_audit() -> dict:
    return _json("audit_tables/phase2_extension_audit.json")


def tier_symbol(tier: str) -> str:
    return {t["tier"]: t["symbol"] for t in danger_cfg()["tiers"]}.get(tier, "")


@st.cache_resource
def headline() -> dict:
    """The four headline numbers, read from the exported audit files (never hard-coded)."""
    tc = audit_table("rq1_tier_counts.csv").set_index("Unnamed: 0")["strict cut-off 0.9"]
    ext = extension_audit()
    same = audit_table("rq4_same_name_brands.csv")
    return {"strict_pairs": int(tc[["Critical", "High", "Moderate"]].sum()), "critical": int(tc["Critical"]),
            "extension_stems": int(ext["same_manufacturer_stems"]), "ext_sample": (ext["sample_confirmed"], ext["sample_size"]),
            "same_name": len(same), "same_name_non_generic": int((~same.generic_named.astype(bool)).sum()),
            "tiers": {t: int(tc[t]) for t in ("Critical", "High", "Moderate")}}


@st.cache_resource
def strict_class_counts(top: int = 8) -> pd.DataFrame:
    """Strict-count pairs per therapeutic class (a pair counts for each class it involves), by tier."""
    p = audit_pairs()
    long = pd.concat([p[["class_a", "tier"]].rename(columns={"class_a": "class"}),
                      p.loc[p.class_a.astype(str) != p.class_b.astype(str), ["class_b", "tier"]].rename(columns={"class_b": "class"})])
    long["class"] = long["class"].astype(str)
    long = long[~long["class"].isin(["", "nan", "(unknown)"])]
    t = long.groupby(["class", "tier"], observed=True).size().unstack(fill_value=0)
    t["total"] = t.sum(axis=1)
    return t.sort_values("total", ascending=False).head(top)


@st.cache_resource
def strict_type_counts() -> pd.DataFrame:
    """Strict-count pairs by pair type (different brands / brand extension) and tier."""
    p = audit_pairs()
    return p.groupby(["pair_type", "tier"], observed=True).size().unstack(fill_value=0)


@st.cache_resource
def same_name_companies() -> dict:
    """(stem, variant) -> 'company: composition | ...' for brand names used for unrelated drugs."""
    s = audit_table("rq4_same_name_brands.csv").fillna("")
    return {(str(a), str(b)): str(c) for a, b, c in zip(s.stem, s.variant, s.compositions_by_company)}


@st.cache_resource
def high_alert_by_stem() -> dict:
    """stem -> (primary composition, ISMP high-alert category or '') from the stem profiles."""
    s = pd.read_parquet(ART / "stem_profiles.parquet", columns=["stem", "primary_ingredients", "high_alert"])
    s = s[s.high_alert.fillna("") != ""]
    return {str(a): (str(b), str(c)) for a, b, c in zip(s.stem, s.primary_ingredients, s.high_alert)}
