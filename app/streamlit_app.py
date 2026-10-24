"""DawaSafe Streamlit app (Phase 7, revised 2026-10-20).

Run locally:  streamlit run app/streamlit_app.py   (from the repo root, so .streamlit/config.toml applies)
Needs app/artifacts/ (python scripts/phase7_export_app_data.py). Works offline, CPU only.

Pages (st.navigation, hidden menu; the top bar in ui.header links them):
  Home, Check a prescription, Check a new brand name (regulator mode), Explore the data, About & method.
Decision support and research only, not medical advice.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))     # src layout without installing (e.g. Streamlit Community Cloud)

import streamlit as st  # noqa: E402

import loaders  # noqa: E402
import theme  # noqa: E402
import ui  # noqa: E402

st.set_page_config(page_title="DawaSafe: look-alike medicine names", page_icon="💊", layout="wide",
                   initial_sidebar_state="collapsed")

pages = [st.Page(ui.PAGES["home"], title="DawaSafe", default=True),
         st.Page(ui.PAGES["rx"], title="Check a prescription · DawaSafe", url_path="check-prescription"),
         st.Page(ui.PAGES["regulator"], title="Check a new brand name · DawaSafe", url_path="check-brand-name"),
         st.Page(ui.PAGES["explore"], title="Explore the data · DawaSafe", url_path="explore"),
         st.Page(ui.PAGES["about"], title="About & method · DawaSafe", url_path="about")]
page = st.navigation(pages, position="hidden")

ui.load_css()
theme.apply()           # light/dark: session choice > ?theme= in the URL > system setting > light
ui.header()
page.run()
ui.footer(loaders.manifest()["mode"])
