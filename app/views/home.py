"""Home: the problem, the two tools, why it matters (cited facts only), what we found, how it works."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

import loaders
import ui
from ui import esc, html_block, icon

# --- hero: the problem in one line, with a real look-alike pair from the catalogue ---
with st.container(key="hero"):
    html_block(f"""
<div class="ds-hero">
  <span class="ds-pill-light">{icon('pill', 16)} India has 2.5 lakh+ medicine brands</span>
  <h1>Medicine names that look alike can hide completely different drugs</h1>
  <p class="sub">Look-alike/sound-alike (LASA) names are brand names that are easy to misread on a prescription
  or mishear at the pharmacy counter. DawaSafe finds them, explains the difference and reminds you to confirm.</p>
  <div class="ds-names">
    <div class="ds-name"><div class="brand">Olvance</div><div class="drug">olmesartan</div>
      <div class="use">for blood pressure</div></div>
    <div class="ds-vs">vs</div>
    <div class="ds-name"><div class="brand">Oleanz</div><div class="drug">olanzapine</div>
      <div class="use">an antipsychotic</div></div>
  </div>
  <div class="note">Two real brands from the Indian catalogue with similar names and very different uses.</div>
</div>""")
    with st.container(key="hero_buttons", horizontal=True, horizontal_alignment="center", gap="small"):
        st.page_link(ui.PAGES["rx"], label="Check a prescription", icon=":material/arrow_forward:", icon_position="right")
        st.page_link(ui.PAGES["explore"], label="See what we found", icon=":material/bar_chart:", icon_position="right")

# --- the two tools ---
ui.section("Two tools", "What would you like to check?",
           "Both work offline from our processed data and explain every warning in plain words.", "search")
a, b = st.columns(2, gap="medium")
with a.container(key="card_action_rx"):
    html_block(f"""<div class="ds-action"><span class="ds-icon">{icon('doc')}</span>
<h3>Have a prescription? Check it for look-alike names</h3>
<p>Upload a photo of a printed prescription or pharmacy bill, or type the brand names. We flag names that are
known or likely to be mixed up and show what each medicine contains and is used for.</p></div>""")
    if st.button("Check a prescription", type="primary", key="go_rx", icon=":material/arrow_forward:"):
        st.switch_page(ui.PAGES["rx"])
with b.container(key="card_action_reg"):
    html_block(f"""<div class="ds-action"><span class="ds-icon">{icon('building')}</span>
<h3>Launching or reviewing a brand name? Screen it against existing brands</h3>
<p>Type a proposed name to see which existing Indian brands it could be confused with, with a model score,
a risk tier and the reasons the names look or sound alike.</p></div>""")
    if st.button("Screen a brand name", type="primary", key="go_reg", icon=":material/arrow_forward:"):
        st.switch_page(ui.PAGES["regulator"])

# --- why it matters: facts only from the cited sources (CLAUDE.md, section 2) ---
# The "39% of medication errors" survey fact is left out until the team has its full reference (2026-10-21).
ui.section("Why it matters", "A known risk with few safeguards in India",
           "What published sources say about look-alike medicine names.", "alert")
FACTS = [
    ("FDA", "The US FDA screens proposed drug names for look-alike and sound-alike risk with phonetic and "
            "spelling analysis (POCA). India's regulator, CDSCO, has no such tool.",
     "US FDA, Phonetic and Orthographic Computer Analysis (POCA)"),
    ("2026", "CDSCO opened a stakeholder consultation on brand-name extensions (Plus, Forte, DS, MR, -D, -H) "
             "that contain different drugs.", "CDSCO stakeholder consultation on brand-name extensions, 2026"),
    ("Few studies", "Look-alike/sound-alike names in India have seen very little research.",
     "Neelakantan, Sharma & Kulkarni, Lancet Regional Health: Southeast Asia, 2024"),
]
for col, (big, text, cite) in zip(st.columns(len(FACTS), gap="small"), FACTS):
    col.markdown(f'<div class="ds-card fact"><div class="ds-fact-num">{esc(big)}</div><p>{esc(text)}</p>'
                 f'<div class="cite">Source: {esc(cite)}</div></div>', unsafe_allow_html=True)

# --- what we found (numbers read from the exported audit files) ---
h = loaders.headline()
ui.section("What we found", "Confusable names across the Indian market",
           "A market-wide scan of brand names in the A-Z catalogue (about 2022), counting only pairs whose "
           "medicines differ and whose names score at least 0.9 on our model (strict cut-off).", "chart")
cards = [
    ("Confusable pairs", f"{h['strict_pairs']:,}", "Brand-name pairs whose names look or sound alike and whose "
     "medicines differ.", "layers"),
    ("Involve a high-alert drug", f"{h['critical']:,}", "Of those pairs, the ones where either medicine is a "
     "high-alert drug, where a mix-up can cause serious harm.", "alert"),
    ("Brand extensions, different drugs", f"{h['extension_stems']:,}", "Brand names whose suffix versions "
     "(like Pan vs Pan-D) contain different drugs.", "copy"),
    ("Same name, different companies", f"{h['same_name']:,}", "Identical brand names used by different "
     "companies for drugs that share no ingredient.", "building"),
]
for col, c in zip(st.columns(4, gap="small"), cards):
    col.markdown(ui.kpi(*c), unsafe_allow_html=True)

st.write("")
c1, c2, c3 = st.columns(3, gap="small")
tiers = ["Critical", "High", "Moderate"]
with c1:
    with ui.chart_card("tiers", "Risk tiers", "Confusable pairs by how harmful a mix-up could be"):
        v = [h["tiers"][t] for t in tiers]
        fig = go.Figure(go.Bar(x=v, y=tiers, orientation="h", marker_color=[ui.tier_color(t) for t in tiers],
                               text=[f"{x:,}" for x in v], textposition="outside", cliponaxis=False,
                               textfont=dict(color=ui.c("heading")), hovertemplate="%{y}: %{x:,}<extra></extra>"))
        fig.update_yaxes(autorange="reversed", showgrid=False)
        fig.update_xaxes(showticklabels=False, showgrid=False, range=[0, max(v) * 1.25])
        st.plotly_chart(ui.style_fig(fig, 260, legend=False), config={"displayModeBar": False})
with c2:
    with ui.chart_card("classes", "Top therapeutic classes", "Confusable pairs involving each class"):
        cc = loaders.strict_class_counts(6).iloc[::-1]
        labels = [ui.nice_class(x) for x in cc.index]
        fig = go.Figure(go.Bar(x=cc["total"], y=labels, orientation="h", marker_color=ui.c("chart-primary"),
                               hovertemplate="%{y}: %{x:,} pairs<extra></extra>"))
        st.plotly_chart(ui.style_fig(fig, 260, legend=False), config={"displayModeBar": False})
with c3:
    with ui.chart_card("ext", "Brand extensions", "Confusable pairs within one brand name vs across brands"):
        tc = loaders.strict_type_counts()
        fig = go.Figure()
        for t in tiers:
            fig.add_bar(name=t, x=[tc.loc[i, t] if i in tc.index else 0 for i in ["different brands", "brand extension"]],
                        y=["Different brands", "Same brand, other suffix"], orientation="h", marker_color=ui.tier_color(t),
                        hovertemplate=t + ": %{x:,}<extra></extra>")
        totals = [int(tc.loc[i].sum()) if i in tc.index else 0 for i in ["different brands", "brand extension"]]
        fig.add_scatter(x=totals, y=["Different brands", "Same brand, other suffix"], mode="text", showlegend=False,
                        text=[f"  {t:,}" for t in totals], textposition="middle right", hoverinfo="skip",
                        textfont=dict(color=ui.c("heading")), cliponaxis=False)
        fig.update_layout(barmode="stack", legend_traceorder="normal")
        fig.update_yaxes(autorange="reversed", showgrid=False)
        fig.update_xaxes(range=[0, max(totals) * 1.6], showticklabels=False)   # totals are printed on the bars
        st.plotly_chart(ui.style_fig(fig, 260).update_layout(margin=dict(r=60)), config={"displayModeBar": False})

with st.container(horizontal=True, horizontal_alignment="center"):
    if st.button("See all data", icon=":material/table_view:", key="go_explore"):
        st.switch_page(ui.PAGES["explore"])

# --- how it works ---
ui.section("How it works", "From a name to a warning", "", "wave")
man = loaders.manifest()
steps = [("Step 1", "Name data", f"{man['products']:,} Indian products from the A-Z catalogue, cleaned into "
          f"{man['brand_stems']:,} brand names, their suffixes and ingredients."),
         ("Step 2", "Similarity", "Each pair of names is compared on spelling, sound, Indian-English pronunciation and "
          "handwriting look-alike letters."),
         ("Step 3", "Score x danger", "A machine-learning model gives a confusability score, multiplied by how harmful "
          "a mix-up of the two medicines would be."),
         ("Step 4", "Alerts", "Known and likely mix-ups are shown with what each medicine is, and a reminder to "
          "confirm with your doctor or pharmacist.")]
html_block('<div class="ds-steps">' + "".join(
    f'<div class="ds-step"><span class="n">{esc(n)}</span><h4>{esc(t)}</h4><p>{esc(d)}</p></div>'
    for n, t, d in steps) + "</div>")
