"""DawaSafe Streamlit app (Phase 7).

Run locally:  streamlit run app/streamlit_app.py
Needs app/artifacts/ (python scripts/phase7_export_app_data.py). Works offline.

Tabs: prescription check, strip check (postponed), regulator mode, market dashboard.
Decision support and research only, not medical advice.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))     # src layout without installing (e.g. Streamlit Community Cloud)

import streamlit as st  # noqa: E402

import loaders  # noqa: E402
import tab_dashboard  # noqa: E402
import tab_prescription  # noqa: E402
import tab_regulator  # noqa: E402
from dawasafe.rx.ocr import available_engines  # noqa: E402

st.set_page_config(page_title="DawaSafe", page_icon="💊", layout="wide")

DISCLAIMER = ("**Decision support and research only, not medical advice.** A warning means a *possible* mix-up, "
              "not an error. Always confirm with your doctor or pharmacist, and do not stop, switch or change "
              "any medicine on your own.")


def sidebar() -> tuple[list[str], str]:
    engines = available_engines()
    st.session_state["engines"] = engines
    with st.sidebar:
        st.title("💊 DawaSafe")
        st.caption("Look-alike/sound-alike medicine brand names in India")
        st.warning(DISCLAIMER)
        if engines:
            engine = st.selectbox("OCR engine", engines, format_func=lambda e: tab_prescription.ENGINE_LABEL[e])
        else:
            engine = ""
            st.info("No OCR engine available here: photo upload is off; typed names still work.")
        if "paddleocr" not in engines and "tesseract" in engines:
            st.info("This version reads photos with Tesseract only (PaddleOCR is not available here). "
                    "Tesseract is less accurate on blurred or dark photos.")
        m = loaders.manifest()
        if m["mode"] == "deploy":
            st.caption("Public version: the ISMP list of confused names is not included (licence); known "
                       "confusions come from the published Indian studies only.")
        st.caption("Data: A-Z Medicine Dataset of India (prices as of about 2022) and published Indian LASA pairs. "
                   "Student research project, Vishwakarma Institute of Technology, Pune.")
    return engines, engine


def main() -> None:
    engines, engine = sidebar()
    st.markdown(f"<div style='padding:0.4rem 0.8rem;border-left:4px solid #d9534f;background:#d9534f14'>"
                f"{DISCLAIMER.replace('**', '').replace('*', '')}</div>", unsafe_allow_html=True)
    t1, t2, t3, t4 = st.tabs(["Prescription check", "Strip check", "Regulator mode", "Market dashboard"])
    with t1:
        tab_prescription.render(engines, engine)
    with t2:
        st.subheader("Strip check")
        st.info("Comparing a prescription with a photo of the medicine strip you received is planned but not "
                "available yet. Until then, compare the name and ingredients on the strip with the prescription "
                "yourself, and ask your pharmacist if anything differs.")
    with t3:
        tab_regulator.render()
    with t4:
        tab_dashboard.render()


main()
