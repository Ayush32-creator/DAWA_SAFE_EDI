"""Tab 4: market dashboard (brand-name audit results, Phase 4).

Follows the team's reporting decisions: lead with the tier counts and the strict cut-off
count, show how the count changes with the threshold, present the top 25 as illustrative
examples, keep generic-chain products out of the main tables, and highlight brand extensions
with different drugs and cross-company name collisions (CDSCO 2026 consultation).
"""
from __future__ import annotations

import plotly.express as px
import streamlit as st

import loaders

TIERS = ["Critical", "High", "Moderate"]


def render() -> None:
    st.subheader("Market dashboard: look-alike/sound-alike brand names in India")
    st.caption("Brand-name pairs from the A-Z catalogue (prices as of about 2022) whose names are confusable "
               "and whose medicines differ. Generic-chain products (company + generic name) are excluded from "
               "these tables.")
    tc = loaders.audit_table("rq1_tier_counts.csv").set_index("Unnamed: 0")
    thr = loaders.scorer()[2]
    strict = tc["strict cut-off 0.9"]
    ext = loaders.extension_audit()
    same = loaders.audit_table("rq4_same_name_brands.csv")

    c = st.columns(4)
    c[0].metric("Confusable pairs (strict)", f"{int(strict[TIERS].sum()):,}",
                help="Brand-name pairs with different drugs whose names score >= 0.9 (strict cut-off).")
    c[1].metric("With a high-alert drug", f"{int(strict['Critical']):,}",
                help="Of the strict-count pairs, those where either drug is on the ISMP high-alert list (Critical).")
    c[2].metric("Brand extensions, different drugs", f"{ext['same_manufacturer_stems']:,}",
                help=f"Brand stems (one manufacturer, strict count) selling different drugs under variants of the same "
                     f"name, e.g. Pan vs Pan-D. Manual check: {ext['sample_confirmed']}/{ext['sample_size']} sampled "
                     "stems confirmed.")
    c[3].metric("Same name, unrelated drugs", f"{len(same):,}",
                help=f"Brand names used by different companies for drugs that share no ingredient "
                     f"({int((~same.generic_named.astype(bool)).sum()):,} excluding generic-named products).")
    st.info("Brand extensions (e.g. Pan vs Pan-D) and identical names used for unrelated drugs are the practices "
            "addressed by CDSCO's 2026 stakeholder consultation on brand-name extensions.")

    st.markdown(f"#### Risk tiers at the model threshold ({thr:.2f}) and at the strict cut-off (0.9)")
    t = tc.loc[TIERS, ["main (class unknown 0.7)", "strict cut-off 0.9"]].rename(
        columns={"main (class unknown 0.7)": f"threshold {thr:.2f}", "strict cut-off 0.9": "strict 0.9"})
    t.index = [f"{loaders.tier_symbol(x)} {x}" for x in t.index]
    st.dataframe(t.style.format("{:,.0f}"), width="stretch")

    curve = loaders.audit_table("rq1_threshold_curve.csv")
    fig = px.line(curve, x="threshold", y=["confusable, different compositions", "of which high-alert (Critical)"],
                  log_y=True, labels={"value": "pairs (log scale)", "variable": ""},
                  title="How the count of confusable pairs depends on the threshold")
    fig.add_vline(x=thr, line_dash="dot", annotation_text="model threshold")
    fig.add_vline(x=0.9, line_dash="dash", annotation_text="strict 0.9")
    st.plotly_chart(fig, width="stretch")

    st.markdown("#### Classes and confusion types")
    a, b = st.columns(2)
    cls = loaders.audit_table("rq1_by_therapeutic_class.csv").head(15)
    a.plotly_chart(px.bar(cls, y="class", x=TIERS, orientation="h", title="Confusable pairs by class (top 15)",
                          labels={"value": "pairs", "variable": "tier"}).update_layout(yaxis={"autorange": "reversed"}),
                   width="stretch")
    b.dataframe(loaders.audit_table("rq4_confusion_types.csv"), hide_index=True, width="stretch")

    st.markdown("#### Find pairs (strict cut-off 0.9)")
    p = loaders.audit_pairs()
    f1, f2, f3 = st.columns([1, 2, 2])
    tiers = f1.multiselect("Tier", TIERS, default=["Critical"])
    classes = sorted((set(p.class_a.dropna().astype(str)) | set(p.class_b.dropna().astype(str))) - {""})
    cl = f2.multiselect("Class (either brand)", classes)
    q = f3.text_input("Brand name contains")
    sel = p[p.tier.isin(tiers)] if tiers else p
    if cl:
        sel = sel[sel.class_a.isin(cl) | sel.class_b.isin(cl)]
    if q.strip():
        ql = q.strip().lower()
        sel = sel[sel.brand_a.str.lower().str.contains(ql, regex=False) | sel.brand_b.str.lower().str.contains(ql, regex=False)]
    st.caption(f"{len(sel):,} pairs; showing the 500 with the highest risk (confusability x danger).")
    st.dataframe(sel.head(500), hide_index=True, width="stretch")

    with st.expander("Top 25 highest-risk brand-name pairs (illustrative examples)"):
        st.caption("Illustrative only: many pairs have near-identical scores, so the exact ranking is unstable "
                   "and changes with small model or data changes.")
        st.dataframe(loaders.audit_table("rq4_top25_dangerous_pairs.csv"), hide_index=True, width="stretch")
