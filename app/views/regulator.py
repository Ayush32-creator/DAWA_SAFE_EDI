"""Check a new brand name (regulator mode): a proposed name -> closest existing Indian brands, scores, reasons."""
from __future__ import annotations

import streamlit as st

import loaders
import ui
from ui import esc, html_block

ui.page_title("Regulator mode", "Check a new brand name",
              "See which existing Indian brands a proposed name could be confused with, scored by the DawaSafe "
              "confusability model, in the spirit of the US FDA's name screening. It supports, but does not "
              "replace, expert review.", "building")

with st.container(key="panel_screen"):
    c1, c2 = st.columns(2, gap="medium")
    name = c1.text_input("Proposed brand name", placeholder="e.g. Olvanse")
    ingredients = c2.text_input("Intended ingredients (optional)", placeholder="e.g. olmesartan medoxomil")
    classes = sorted(c for c in loaders.stem_info().therapeutic_class.dropna().unique() if c)
    cls = c1.selectbox("Therapeutic class (optional)", [""] + classes,
                       format_func=lambda c: ui.nice_class(c) if c else "Not specified")
    top = c2.slider("Brands to show", 5, 50, 20)
    go = st.button("Screen name", type="primary", icon=":material/search:")
    st.caption("Without ingredients, only name similarity is shown. With ingredients, each clash also gets a "
               "danger tier (same drug < same class < different class < high-alert drug involved).")

if go and name.strip():
    st.session_state["reg_query"] = (name, ingredients, cls, top)
q = st.session_state.get("reg_query")
if q:
    name, ingredients, cls, top = q
    with st.spinner("Building the name index (about 15 seconds, once) and scoring candidate brands…"):
        r = loaders.screener().screen(name, ingredients, cls, top=top)
    t = r["table"]
    thr = loaders.scorer()[2]
    ui.section("Results", f"Closest existing brands to “{name.strip()}”",
               "Confusability is a model estimate between 0 and 1; tiers need the intended ingredients.", "search")
    if r["exists"]:
        e = r["existing"]
        html_block(f'<div class="ds-note">The name <b>{esc(e["display"])}</b> already exists in the catalogue '
                   f'({esc(e["composition"] or "composition not listed")}). Identical names cannot be judged by '
                   "similarity; check the same-name list in Explore the data.</div>")
    if t.empty:
        st.info("No existing brand looks or sounds similar enough to be proposed by the candidate search.")
    else:
        n_conf = int(t.confusable.sum())
        k = st.columns(3, gap="small")
        k[0].markdown(ui.kpi("Brands compared", f"{len(t)}", "The closest existing names found by the candidate "
                             "search.", "search"), unsafe_allow_html=True)
        k[1].markdown(ui.kpi("Above the model threshold", f"{n_conf}", f"Confusability at least {thr:.2f}, the "
                             "model's operating threshold.", "alert"), unsafe_allow_html=True)
        top1 = t.iloc[0]
        k[2].markdown(ui.kpi("Closest brand", str(top1.existing_brand), f"Confusability {top1.confusability:.2f}.",
                             "layers"), unsafe_allow_html=True)
        if ingredients.strip():
            st.caption(f"Ingredients read as: {r['intended'] or '(none recognised)'}"
                       + (f"; high-alert medicine ({r['intended_high_alert']})" if r.get("intended_high_alert") else ""))
        st.write("")
        show = t.copy()
        if "tier" in show:
            show.insert(0, "tier", [x or "-" for x in show.pop("tier")])
        show["existing_high_alert"] = show.existing_high_alert.replace("", "-")
        if "therapeutic_class" in show:
            show["therapeutic_class"] = show.therapeutic_class.map(ui.nice_class)
        with ui.chart_card("screen_table", "Existing brands, closest first"):
            st.dataframe(show, hide_index=True, width="stretch",
                         column_config={"confusability": st.column_config.ProgressColumn(
                             "confusability", min_value=0, max_value=1, format="%.2f"),
                             "why_similar": st.column_config.TextColumn("why similar", width="large")})
            st.download_button("Download as CSV", t.to_csv(index=False).encode("utf-8"),
                               file_name=f"dawasafe_screen_{r['stem']}.csv", mime="text/csv",
                               icon=":material/download:")
        st.caption("The model was trained on international (ISMP) and published Indian confused pairs; on Indian test "
                   "pairs it ranks true "
                   "partners only moderately well (Phase 4), so treat the scores as a screening aid.")
    st.write("")
    with st.container(horizontal=True, horizontal_alignment="center", gap="small"):
        if st.button("Check a prescription", icon=":material/arrow_forward:"):
            st.switch_page(ui.PAGES["rx"])
