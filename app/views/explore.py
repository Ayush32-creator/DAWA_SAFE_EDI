"""Explore the data: the full market dashboard (brand-name audit, Phase 4).

Follows the team's reporting decisions: lead with the strict cut-off count and the tiers, show
how the count changes with the threshold, keep generic-chain products out of the tables,
highlight brand extensions and cross-company name collisions (CDSCO 2026 consultation), and
present the top 25 as illustrative examples only.
"""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

import loaders
import ui

TIERS = ["Critical", "High", "Moderate"]

ui.page_title("Market dashboard", "Explore the data",
              "Brand-name pairs from the A-Z catalogue (about 2022) whose names are confusable and whose medicines "
              "differ. Generic-chain products (company + generic name) are left out of these tables.", "chart")

h = loaders.headline()
thr = loaders.scorer()[2]
cards = [("Confusable pairs (strict)", f"{h['strict_pairs']:,}", "Different medicines, name score at least 0.9.", "layers"),
         ("With a high-alert drug", f"{h['critical']:,}", "Either medicine is a high-alert drug (Critical tier).", "alert"),
         ("Brand extensions, different drugs", f"{h['extension_stems']:,}",
          f"Brand stems (one company) selling different drugs under suffixes; manual check "
          f"{h['ext_sample'][0]}/{h['ext_sample'][1]} confirmed.", "copy"),
         ("Same name, unrelated drugs", f"{h['same_name']:,}",
          f"Names used by different companies for unrelated drugs ({h['same_name_non_generic']:,} excluding "
          "generic-named products).", "building")]
for col, c in zip(st.columns(4, gap="small"), cards):
    col.markdown(ui.kpi(*c), unsafe_allow_html=True)
st.write("")
st.info("Brand extensions (e.g. Pan vs Pan-D) and identical names used for unrelated drugs are the practices "
        "addressed by CDSCO's 2026 stakeholder consultation on brand-name extensions.", icon=":material/info:")

left, right = st.columns([3, 2], gap="small")
with left:
    with ui.chart_card("curve", "How the count depends on the threshold",
                       "Confusable pairs with different medicines (log scale)"):
        curve = loaders.audit_table("rq1_threshold_curve.csv")
        fig = go.Figure()
        fig.add_scatter(x=curve.threshold, y=curve["confusable, different compositions"], name="all confusable pairs",
                        mode="lines", line=dict(color=ui.c("chart-primary"), width=3))
        fig.add_scatter(x=curve.threshold, y=curve["of which high-alert (Critical)"], name="with a high-alert drug",
                        mode="lines", line=dict(color=ui.tier_color("Critical"), width=3))
        fig.add_vline(x=thr, line_dash="dot", line_color=ui.c("muted"), annotation_text="model threshold",
                      annotation_font_color=ui.c("muted"))
        fig.add_vline(x=0.9, line_dash="dash", line_color=ui.c("heading"), annotation_text="strict 0.9",
                      annotation_font_color=ui.c("heading"))
        fig.update_yaxes(type="log", title="pairs")
        fig.update_xaxes(title="model score threshold")
        st.plotly_chart(ui.style_fig(fig, 330), config={"displayModeBar": False})
with right:
    with ui.chart_card("tiertable", f"Risk tiers at the model threshold ({thr:.2f}) and at 0.9"):
        tc = loaders.audit_table("rq1_tier_counts.csv").set_index("Unnamed: 0")
        t = tc.loc[TIERS, ["main (class unknown 0.7)", "strict cut-off 0.9"]]
        t.columns = [f"threshold {thr:.2f}", "strict 0.9"]
        t.index.name = "tier"
        st.dataframe(t.style.format("{:,.0f}"), width="stretch")
        st.caption("Critical: either medicine is high-alert. High: different therapeutic class (or class "
                   "unknown). Moderate: same class with different ingredients, or the same ingredients at a "
                   "different dose.")

a, b = st.columns(2, gap="small")
with a:
    with ui.chart_card("classes_all", "Confusable pairs by therapeutic class",
                       f"Top 10 classes at the model threshold ({thr:.2f}), by tier"):
        cls = loaders.audit_table("rq1_by_therapeutic_class.csv")
        cls = cls[cls["class"] != "(unknown)"].head(10).iloc[::-1]
        fig = go.Figure()
        for tier in TIERS:
            fig.add_bar(y=[ui.nice_class(c) for c in cls["class"]], x=cls[tier], name=tier, orientation="h",
                        marker_color=ui.tier_color(tier), hovertemplate=tier + ": %{x:,}<extra></extra>")
        fig.update_layout(barmode="stack", legend_traceorder="normal")
        fig.update_yaxes(showgrid=False)
        st.plotly_chart(ui.style_fig(fig, 380), config={"displayModeBar": False})
with b:
    with ui.chart_card("types", "Confusion types", f"Candidate pairs at the model threshold ({thr:.2f})"):
        ct = loaders.audit_table("rq4_confusion_types.csv")
        ct["share Critical+High"] = (ct["share Critical+High"] * 100).round(1)
        counts = [c for c in ct.columns if c not in ("confusion type", "share Critical+High")]
        st.dataframe(ct.style.format({**{c: "{:,.0f}" for c in counts}, "share Critical+High": "{:.1f}%"}),
                     hide_index=True, width="stretch")

with ui.chart_card("finder", "Find pairs (strict cut-off 0.9)", "Filter by tier, class or brand name"):
    p = loaders.audit_pairs()
    f1, f2, f3 = st.columns([1, 2, 2])
    tiers = f1.multiselect("Tier", TIERS, default=["Critical"])
    classes = sorted((set(p.class_a.dropna().astype(str)) | set(p.class_b.dropna().astype(str))) - {""})
    cl = f2.multiselect("Class (either brand)", classes, format_func=ui.nice_class)
    q = f3.text_input("Brand name contains")
    sel = p[p.tier.isin(tiers)] if tiers else p
    if cl:
        sel = sel[sel.class_a.isin(cl) | sel.class_b.isin(cl)]
    if q.strip():
        ql = q.strip().lower()
        sel = sel[sel.brand_a.str.lower().str.contains(ql, regex=False) | sel.brand_b.str.lower().str.contains(ql, regex=False)]
    st.caption(f"{len(sel):,} pairs; showing the 500 with the highest risk (confusability x danger).")
    st.dataframe(sel.head(500), hide_index=True, width="stretch",
                 column_config={"confusability": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
                                "risk": st.column_config.NumberColumn(format="%.3f")})

with st.expander("Top 25 highest-risk brand-name pairs (illustrative examples)"):
    st.caption("Illustrative only: many pairs have near-identical scores, so the exact ranking is unstable and "
               "changes with small model or data changes.")
    st.dataframe(loaders.audit_table("rq4_top25_dangerous_pairs.csv"), hide_index=True, width="stretch")
