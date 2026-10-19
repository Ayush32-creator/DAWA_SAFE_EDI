"""Tab 3: regulator mode (screen a proposed brand name against existing Indian brands)."""
from __future__ import annotations

import streamlit as st

import loaders


def render() -> None:
    st.subheader("Regulator mode: screen a proposed brand name")
    st.caption("Lists existing Indian brands (A-Z catalogue, prices as of about 2022) that a proposed name could be "
               "confused with, using the DawaSafe confusability model, in the spirit of the US FDA's name screening. "
               "It supports, but does not replace, expert review.")
    c1, c2 = st.columns([1, 1])
    name = c1.text_input("Proposed brand name", placeholder="e.g. Olvanse")
    ingredients = c2.text_input("Intended ingredients (optional)", placeholder="e.g. olmesartan medoxomil")
    classes = sorted(c for c in loaders.stem_info().therapeutic_class.dropna().unique() if c)
    cls = c1.selectbox("Therapeutic class (optional)", [""] + classes)
    top = c2.slider("Brands to show", 5, 50, 20)
    if not st.button("Screen name", type="primary") or not name.strip():
        st.caption("Without ingredients, only name similarity is shown; with ingredients, each clash also gets a "
                   "danger tier (same drug < same class < different class < high-alert drug involved).")
        return
    s = loaders.screener()
    with st.spinner("Scoring candidate brands ..."):
        r = s.screen(name, ingredients, cls, top=top)
    if r["exists"]:
        e = r["existing"]
        comp = e["composition"] or "composition not listed"
        st.error(f"The name **{e['display']}** already exists in the catalogue ({comp}). Identical names cannot "
                 "be judged by similarity; see the same-name check.")
    t = r["table"]
    if t.empty:
        st.info("No existing brand looks or sounds similar enough to be proposed by the candidate search.")
        return
    thr = loaders.scorer()[2]
    n_conf = int(t.confusable.sum())
    st.markdown(f"**{n_conf}** of the {len(t)} closest brands are above the model's confusability threshold "
                f"({thr:.2f}).")
    if ingredients.strip():
        st.caption(f"Ingredients read as: {r['intended'] or '(none recognised)'}"
                   + (f"; high-alert medicine ({r['intended_high_alert']})" if r.get("intended_high_alert") else ""))
    show = t.copy()
    if "tier" in show:
        show.insert(0, "tier", [f"{loaders.tier_symbol(x)} {x}" for x in show.pop("tier")])
    show["existing_high_alert"] = show.existing_high_alert.replace("", "-")
    st.dataframe(show, hide_index=True, width="stretch",
                 column_config={"confusability": st.column_config.ProgressColumn("confusability", min_value=0,
                                                                                 max_value=1, format="%.2f"),
                                "why_similar": st.column_config.TextColumn("why similar", width="large")})
    st.download_button("Download as CSV", t.to_csv(index=False).encode("utf-8"),
                       file_name=f"dawasafe_screen_{r['stem']}.csv", mime="text/csv")
    st.caption("Confusability is a model estimate (0-1) trained on international (ISMP) confused pairs and "
               "Indian pairs; on Indian test pairs it ranks true partners only moderately well (Phase 4), "
               "so treat it as a screening aid.")
