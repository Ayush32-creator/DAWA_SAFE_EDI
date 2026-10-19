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
    return BrandMatcher(stem_info().stem.astype(str).tolist(), alert_index().unit_suffixes())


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
