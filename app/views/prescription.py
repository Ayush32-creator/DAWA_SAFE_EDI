"""Check a prescription: photo of a printed prescription (OCR) or typed brand names -> cards with alerts.

Per medicine: name, Contains, Class, Used for. Per flagged partner (known confusion, possible
confusion, escalated brand extension) and for same-name warnings: the partner's Contains/Class/Used for,
risk tier, why the names are similar (SHAP-based) and a neutral comparison line that ends with
"confirm with your doctor or pharmacist". Other brand extensions are one soft "Check the suffix"
note per medicine (neutral colour, no tier, not counted as a warning). Nothing here tells the
user which one to take.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

import loaders
import ui
from dawasafe.models.explain import contributions_and_reasons
from dawasafe.models.pairdata import unit_features
from dawasafe.rx.alerts import EXTENSION, KNOWN, POSSIBLE, use_phrase
from dawasafe.rx.match import name_part
from dawasafe.rx.ocr import ENGINES, available_engines
from dawasafe.risk.danger import danger_levels
from dawasafe.risk.screen import base_key
from dawasafe.rx.pipeline import check_prescription, check_typed
from ui import esc, html_block

ENGINE_LABEL = {"paddleocr": "PaddleOCR (most accurate, about 1 minute per photo on CPU)",
                "tesseract": "Tesseract (fast, weaker on blurred or dark photos)"}
SPINNER = {"paddleocr": "Reading your prescription… about 1 minute with PaddleOCR",
           "tesseract": "Reading your prescription… a few seconds with Tesseract"}
NO_USE = "Use not available in our data"
TYPE_LABEL = {KNOWN: ("Known confusion", "known", "alert"), POSSIBLE: ("Possible confusion", "possible", ""),
              EXTENSION: ("Brand extension", "extension", "warn")}


@st.cache_resource
def engines() -> list[str]:
    return available_engines()


def run_ocr(path: str, engine: str) -> tuple[list[dict], str]:
    """OCR segments and the engine actually used (PaddleOCR falls back to Tesseract on failure)."""
    try:
        return ENGINES[engine]().read(path), engine
    except Exception as e:  # noqa: BLE001 - any OCR failure falls back, the user is told
        if engine == "paddleocr" and "tesseract" in engines():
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
    """Lines that look like medicines but match no catalogue brand (shown so nothing is silently dropped).
    Composition lines printed under a brand are not medicines and are not listed."""
    m, out = loaders.matcher(), []
    found = {f.text for f in m.match_segments(segments)}
    comp = m.composition_lines(segments)
    for i, s in enumerate(segments):
        c = m.candidate(s["text"])
        if c and i not in comp and s["text"] not in found and name_part(c[0]):
            out.append(s["text"])
    return out


def compare_line(a: str, a_use: str, b: str, b_use: str) -> str:
    """Neutral comparison of the two uses; never says which medicine to take."""
    pa = f"{a} is used for {use_phrase(a_use)}." if a_use else f"{a}: use not available in our data."
    pb = f"{b} is used for {use_phrase(b_use)}." if b_use else f"{b}: use not available in our data."
    return (f"{pa} {pb} If this doesn't match why you were prescribed it, confirm with your doctor or pharmacist "
            "before taking it.")


def danger_tier(stem_a: str, comp_a: str, cls_a: str, stem_b: str, comp_b: str, cls_b: str) -> str:
    """Tier of a *published* pair that has no model score: the confusion is documented, so the tier is the
    danger level of the two compositions alone (config/danger.json; same rules as the market audit).
    High-alert uses the stem's primary composition, so it applies only when the unit has that composition."""
    if not comp_a or not comp_b:
        return ""
    ka, kb = base_key(comp_a), base_key(comp_b)
    if ka == kb:
        rel = "same_ingredients_diff_dose"
    elif not cls_a or not cls_b:
        rel = "diff_ingredients_class_unknown"
    else:
        rel = "diff_ingredients_same_class" if cls_a == cls_b else "different_class"
    ha = loaders.high_alert_by_stem()
    high = any(s in ha and base_key(ha[s][0]) == base_key(c) for s, c in ((stem_a, comp_a), (stem_b, comp_b)))
    cfg = loaders.danger_cfg()
    d = float(danger_levels([rel], [high], cfg)[0])
    return next(t["tier"] for t in sorted(cfg["tiers"], key=lambda t: -t["min_danger"]) if d >= t["min_danger"])


def facts(contains: str, cls: str, use: str) -> str:
    def cell(k, v, missing):
        return (f'<div><div class="k">{k}</div><div class="v{" missing" if not v else ""}">'
                f'{esc(ui.nice_class(v) if k == "Class" else v) if v else missing}</div></div>')
    return ('<div class="ds-facts">' + cell("Contains", contains, "Not listed in our data")
            + cell("Class", cls, "Not listed in our data") + cell("Used for", use, NO_USE) + "</div>")


def partner_card(med, p, why: list[str]) -> str:
    label, cls, tag = TYPE_LABEL[p.alert_type]
    if p.alert_type == EXTENSION and p.different_company:
        label = "Similar name, different company"      # same stem, different manufacturer (wording only)
    if not p.tier:
        p.tier = danger_tier(med.medicine.stem, med.composition, med.therapeutic_class, p.stem, p.composition,
                             p.therapeutic_class)
    body = [f'<div class="phead"><span class="pname">{esc(p.display)}</span>'
            f'<span class="ds-tag {tag}">{label}</span>{ui.tier_badge(p.tier)}</div>',
            facts(p.composition, p.therapeutic_class, p.use),
            f'<div class="msg">{esc(p.message(med.display, med.composition))}</div>']
    if why:
        body.append('<div class="ds-subhead">Why the names are similar</div>'
                    '<ul class="why">' + "".join(f"<li>{esc(w)}</li>" for w in why) + "</ul>")
    body.append(f'<div class="cmp">{esc(compare_line(med.display, med.use, p.display, p.use))}</div>')
    if p.alert_type != EXTENSION:          # within one brand the context clues cannot tell the units apart
        clues = " ".join(p.reasons[1:])    # [0] only restates the printed name
        body.append(f'<div class="intent"><b>Which one was intended?</b> {esc(p.verdict)}'
                    + (f" Clues: {esc(clues)}" if clues else "") + "</div>")
    return f'<div class="ds-partner {cls}">' + "".join(body) + "</div>"


def suffix_note(med, notes) -> str:
    """Soft notes for the brand's other units with different ingredients (informational, not warnings).

    Units from the same company: one neutral "Check the suffix" line, collapsed (post-evaluation app change,
    2026-10-26, to reduce note overload): "N related products with other suffixes", which expands to the
    safety text and the list. Units with the same stem from a different company: a "Similar name, different
    company" box, always open (wording only; same note logic).
    """
    same = [p for p in notes if not p.different_company]
    other = [p for p in notes if p.different_company]
    out = ""
    if same:
        items = "".join(f"<li><b>{esc(p.display)}</b>: {esc(p.composition)}</li>" for p in same)
        n = len(same)
        out += (f'<details class="ds-partner note ds-collapsed"><summary><span class="ds-tag neutral">Check the suffix'
                f'</span> {n} related product{"s" if n > 1 else ""} with other suffixes'
                f'<span class="ds-show">show</span></summary>'
                f'<div class="msg">{esc(med.display)} is also sold under the same brand name with other letters after '
                f'the name, and these contain different medicines. Check that the name on your strip matches your '
                f'prescription; if it does not, confirm with your doctor or pharmacist.</div>'
                f'<ul class="why">{items}</ul></details>')
    if other:
        items = "".join(f"<li>{esc(p.message(med.display))}</li>" for p in other)
        out += (f'<div class="ds-partner note"><div class="phead"><span class="ds-tag neutral">Similar name, different '
                f'company</span></div><ul class="why">{items}</ul></div>')
    return out


def same_name_card(med) -> str:
    entries = [e.strip() for e in loaders.same_name_companies().get((med.medicine.stem, med.medicine.variant), "").split("|")
               if e.strip()]
    rows = "".join(f"<li>{esc(e)}</li>" for e in entries[:5])
    more = f"<li>… and {len(entries) - 5} more</li>" if len(entries) > 5 else ""
    return (f'<div class="ds-partner samename"><div class="phead"><span class="pname">{esc(med.display)}</span>'
            f'<span class="ds-tag warn">Same name, different medicines</span></div>'
            f'<div class="msg">The name {esc(med.display)} is used by different companies for unrelated medicines. '
            f'Check the manufacturer and the ingredients printed on the pack, and confirm with your doctor or '
            f'pharmacist.</div>' + (f'<ul class="why">{rows}{more}</ul>' if rows else "") + "</div>")


def n_warnings(r) -> int:
    """Warnings counted for one medicine: partner and same-name warnings, or the look-alike warning of a
    medicine that is not in our data (its closest name's own alerts are not shown)."""
    if not r.found:
        return int(bool(r.lookalikes))
    return len(r.warnings) + int(r.same_name_warning)


def not_found_card(r) -> str:
    """A medicine that is not a catalogue product: one message, no details of the similar name as if it were
    this medicine (no Contains/Class/Used for, no alerts of the similar name)."""
    m = r.medicine
    strength = f" {m.strength}" if m.strength else ""
    name = f"{r.printed or r.written}{strength}"
    parts = [f'<div class="ds-med"><div class="head"><span class="name">{esc(name)}</span><span class="ds-tags">'
             '<span class="ds-tag warn">Not found in our data (2022)</span></span></div>',
             f'<div class="ds-note">Not found in our data (2022). Newer brands are missing, so we cannot show what '
             f'{esc(r.printed or r.written)} contains.' + ("" if r.lookalikes else
             " Please check the exact name on the strip with your pharmacist.") + "</div>"]
    if r.lookalikes:
        parts.append('<div class="ds-partner possible"><div class="phead"><span class="ds-tag warn">Look-alike name'
                     f'</span></div><div class="msg">{esc(r.lookalike_message)}</div></div>')
    return "".join(parts) + "</div>"


def medicine_card(r, why_all) -> str:
    if not r.found:
        return not_found_card(r)
    m = r.medicine
    n = n_warnings(r)
    status = (f'<span class="ds-tag alert">{n} warning{"s" if n > 1 else ""}</span>' if n else
              '<span class="ds-tag neutral">Check the suffix</span>' if r.notes else
              '<span class="ds-tag ok">No mix-up found</span>')
    strength = f" {m.strength}" if m.strength else ""
    parts = [f'<div class="ds-med"><div class="head"><span class="name">{esc(r.display + strength)}</span>'
             f'<span class="ds-tags">{status}</span></div>',
             facts(r.composition, r.therapeutic_class, r.use)]
    if r.composition_note:
        parts.append(f'<div class="ds-note">{esc(r.composition_note)}</div>')
    if r.same_name_warning:
        parts.append(same_name_card(r))
    for p, why in zip(r.warnings, why_all):
        parts.append(partner_card(r, p, why))
    if r.notes:
        parts.append(suffix_note(r, r.notes))
    if not n and not r.notes:
        parts.append('<div class="ds-okline">No known or likely mix-up found for this name in our data. '
                     "This is not a guarantee; if anything looks different from what you expected, ask your "
                     "pharmacist.</div>")
    return "".join(parts) + "</div>"


def reset() -> None:
    for k in ("rx_typed", "rx_segments", "rx_engine_used", "rx_text"):
        st.session_state.pop(k, None)
    st.session_state["rx_upload_n"] = st.session_state.get("rx_upload_n", 0) + 1


# ---------------------------------------------------------------- page
ui.page_title("Prescription check", "Check a prescription for look-alike names",
              "Upload a photo of a printed prescription, e-prescription or pharmacy bill, or type the brand names. "
              "Handwritten prescriptions are not supported yet.", "doc")

NOT_IN_DATA = ("These lines look like medicines but were not found in our data, which is from 2022 (newer brands "
               "are missing); please check them with your pharmacist: ")

eng = engines()
report, segments, typed_missed = None, [], []
with st.container(key="panel_input"):
    mode = st.segmented_control("How would you like to check?", ["Type brand names", "Upload a photo"],
                                default="Type brand names", key="rx_mode", required=True)
    if mode == "Upload a photo":
        if not eng:
            st.error("No OCR engine is installed here, so photos cannot be read. Please type the brand names instead.")
        else:
            c1, c2 = st.columns([3, 2], gap="medium")
            up = c1.file_uploader("Photo or scan of a printed prescription", type=["jpg", "jpeg", "png"],
                                  key=f"rx_upload_{st.session_state.get('rx_upload_n', 0)}")
            engine = c2.selectbox("Reading engine", eng, format_func=lambda e: ENGINE_LABEL[e], key="rx_engine")
            if "paddleocr" not in eng:
                c2.caption("This version reads photos with Tesseract only (PaddleOCR is not available here). "
                           "Tesseract is less accurate on blurred or dark photos.")
            if up is not None:
                c1.image(up, width=360)
                if st.button("Check prescription", type="primary", icon=":material/search:"):
                    with tempfile.TemporaryDirectory() as d:
                        path = Path(d) / f"upload{Path(up.name).suffix.lower()}"
                        path.write_bytes(up.getvalue())
                        with st.spinner(SPINNER.get(engine, "Reading your prescription…")):
                            segments, used = run_ocr(str(path), engine)
                    st.session_state["rx_segments"], st.session_state["rx_engine_used"] = segments, used
            segments = st.session_state.get("rx_segments", []) if up is not None else []
            if segments:
                report = check_prescription(segments, loaders.matcher(), loaders.alert_index(), extensions=True,
                                            compositions=True)
    else:
        text = st.text_area("One medicine per line", height=170, key="rx_text",
                            placeholder="e.g.\nOlvance 20mg\nTab. Pan D\nTelma H")
        if st.button("Check names", type="primary", icon=":material/search:") and text.strip():
            st.session_state["rx_typed"] = text
        typed = st.session_state.get("rx_typed", "")
        if typed:
            report = check_typed(typed.splitlines(), loaders.matcher(), loaders.alert_index(), extensions=True)
            typed_missed = [t.strip() for t in typed.splitlines() if t.strip()
                            and not check_typed([t], loaders.matcher(), loaders.alert_index()).medicines]

if report is not None:
    meds = report.medicines
    flagged = sum(n_warnings(r) > 0 for r in meds)
    ui.section("Results", f"{len(meds)} medicine{'s' if len(meds) != 1 else ''} found, {flagged} with a warning",
               "Each warning is a possible mix-up, not an error. Confirm with your doctor or pharmacist.", "shield")
    if segments:
        st.caption(f"Read with {st.session_state.get('rx_engine_used', '')}.")
        missed = unread_lines(segments)
        if missed:
            st.warning(NOT_IN_DATA + "; ".join(f"'{t}'" for t in missed))
    if typed_missed:
        st.warning(NOT_IN_DATA + "; ".join(f"'{t}'" for t in typed_missed))
    if not meds and not typed_missed:
        st.info("No medicine names were recognised. Try typing the names, one per line.")
    for r in meds:
        why = partner_reasons(r.medicine.stem, r.medicine.variant, r.display, r.warnings) if r.found else []
        html_block(medicine_card(r, why))
    st.write("")
    with st.container(horizontal=True, horizontal_alignment="center", gap="small"):
        st.button("Check another prescription", icon=":material/restart_alt:", on_click=reset)
        if st.button("Screen a new brand name", icon=":material/arrow_forward:"):
            st.switch_page(ui.PAGES["regulator"])
