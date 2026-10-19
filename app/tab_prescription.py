"""Tab 1: prescription check (photo of a printed prescription, or typed brand names)."""
from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

import loaders
from dawasafe.models.explain import contributions_and_reasons
from dawasafe.models.pairdata import unit_features
from dawasafe.rx.alerts import DISCLAIMER, EXTENSION, KNOWN
from dawasafe.rx.match import name_part
from dawasafe.rx.ocr import ENGINES
from dawasafe.rx.pipeline import check_prescription, check_typed

ENGINE_LABEL = {"paddleocr": "PaddleOCR (most accurate, ~1 min per photo on CPU)",
                "tesseract": "Tesseract (fast, weaker on blurred or dark photos)"}


def run_ocr(path: str, engine: str) -> tuple[list[dict], str]:
    """OCR segments and the engine actually used (PaddleOCR falls back to Tesseract on failure)."""
    try:
        return ENGINES[engine]().read(path), engine
    except Exception as e:  # noqa: BLE001 - any OCR failure falls back, the user is told
        if engine == "paddleocr" and "tesseract" in st.session_state.get("engines", []):
            st.warning(f"PaddleOCR failed on this photo ({type(e).__name__}); read with Tesseract instead.")
            return ENGINES["tesseract"]().read(path), "tesseract"
        raise


def partner_reasons(stem: str, variant: str, display: str, partners) -> list[list[str]]:
    """Why each partner was flagged as similar (SHAP-based, plain English).

    Features are computed as in the audit (cross-brand pairs on stems, brand extensions with
    their variants); the facts quoted in the reasons use the same names: the full names
    (with variant) within one brand, the brand stems across brands.
    """
    if not partners:
        return []
    model, feats, _ = loaders.scorer()
    same = [p.stem == stem for p in partners]
    sa = [stem] * len(partners)
    va = [variant if s else "" for s in same]
    vb = [p.variant if s else "" for p, s in zip(partners, same)]
    X = unit_features(sa, va, [p.stem for p in partners], vb)[feats]
    names_a = [display.lower() if s else stem for s in same]
    names_b = [p.display.lower() if s else p.stem for p, s in zip(partners, same)]
    return contributions_and_reasons(model, X, names_a, names_b)


def unread_lines(segments: list[dict]) -> list[str]:
    """Lines that look like medicines but match no catalogue brand (shown so nothing is silently dropped)."""
    m, out = loaders.matcher(), []
    found = {f.text for f in m.match_segments(segments)}
    for s in segments:
        c = m.candidate(s["text"])
        if c and s["text"] not in found and name_part(c[0]):
            out.append(s["text"])
    return out


def show_partner(med, p, why: list[str]) -> None:
    sym = loaders.tier_symbol(p.tier)
    head = f"**{p.display}** ({p.composition or 'composition not listed'})"
    body = [p.message(med.display)]
    if p.tier:
        body.append(f"Risk tier if mixed up: {sym} {p.tier}.")
    body.append(f"*Which one was intended?* {p.verdict}")
    reasons = p.reasons[1:]           # [0] only restates the printed name
    if reasons:
        body.append("Clues: " + " ".join(reasons))
    if why:
        body.append("Why the names are similar: " + " ".join(why))
    {KNOWN: st.error, EXTENSION: st.warning}.get(p.alert_type, st.info)(head + "\n\n" + "\n\n".join(body))


def render(engines: list[str], engine: str) -> None:
    st.subheader("Prescription check")
    st.caption("Reads a printed prescription, e-prescription or pharmacy bill and flags medicine names that are "
               "known or likely to be mixed up. Handwritten prescriptions are not supported yet.")
    mode = st.radio("Input", ["Upload a photo", "Type brand names"], horizontal=True, key="rx_mode")
    report, segments = None, []
    if mode == "Upload a photo":
        if not engines:
            st.error("No OCR engine is installed on this machine; please type the brand names instead.")
            return
        up = st.file_uploader("Photo or scan of a printed prescription", type=["jpg", "jpeg", "png"])
        if up is not None:
            st.image(up, width=420)
            if st.button("Check prescription", type="primary"):
                with tempfile.TemporaryDirectory() as d:
                    path = Path(d) / f"upload{Path(up.name).suffix.lower()}"
                    path.write_bytes(up.getvalue())
                    with st.spinner(f"Reading the prescription with {engine} ..."):
                        segments, used = run_ocr(str(path), engine)
                st.session_state["rx_segments"], st.session_state["rx_engine_used"] = segments, used
        segments = st.session_state.get("rx_segments", []) if up is not None else []
        if segments:
            report = check_prescription(segments, loaders.matcher(), loaders.alert_index(), extensions=True)
    else:
        text = st.text_area("One medicine per line (e.g. 'Olvance 20mg', 'Tab. Pan D')", height=140)
        if st.button("Check names", type="primary") and text.strip():
            st.session_state["rx_typed"] = text
        typed = st.session_state.get("rx_typed", "")
        if typed:
            report = check_typed(typed.splitlines(), loaders.matcher(), loaders.alert_index(), extensions=True)

    if report is None:
        return
    st.divider()
    meds = report.medicines
    c1, c2 = st.columns(2)
    c1.metric("Medicines identified", len(meds))
    c2.metric("Medicines with a warning", len(report.flagged))
    if segments:
        st.caption(f"Read with {st.session_state.get('rx_engine_used', engine)}.")
        missed = unread_lines(segments)
        if missed:
            st.warning("These lines look like medicines but could not be matched to a known brand; please check "
                       "them yourself: " + "; ".join(f"'{t}'" for t in missed))
    if not meds:
        st.info("No medicine names were recognised.")
    for r in meds:
        m = r.medicine
        title = f"{'⚠️ ' if r.flagged else '✅ '}{r.display}{' ' + m.strength if m.strength else ''}"
        with st.expander(title, expanded=r.flagged):
            st.markdown(f"**Contains:** {r.composition or 'not listed'}  \n**Class:** {r.therapeutic_class or 'not listed'}"
                        + (f"  \n**Used for:** {r.use}" if r.use else ""))
            if r.not_found_note:
                st.warning(r.not_found_note + " Please check the exact name on the strip with your pharmacist.")
            if m.score < 100:
                st.caption(f"Printed text '{m.text}' was read as {r.display} (match score {m.score:.0f}/100). "
                           "Please check the name on the prescription.")
            if r.same_name_warning:
                st.warning(f"The name {r.display} is used by different companies for unrelated medicines. Please "
                           "check the manufacturer and the ingredients on the pack, and confirm with your doctor "
                           "or pharmacist.")
            if not r.partners and not r.same_name_warning:
                st.success("No known or likely mix-up found for this name.")
            for p, why in zip(r.partners, partner_reasons(m.stem, m.variant, r.display, r.partners)):
                show_partner(r, p, why)
    st.caption(DISCLAIMER)
