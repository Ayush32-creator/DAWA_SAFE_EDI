"""Shared look of the DawaSafe app: CSS, top navigation, disclaimer, footer, cards, chart style.

Colours come from the light/dark palettes in theme.py (CSS variables for the page, ``c`` and
``tier_color`` for Plotly), so nothing here hard-codes a colour.

Every page calls nothing here directly except the small HTML helpers; ``streamlit_app.py``
draws the header, disclaimer band and footer around the page. Text taken from the data is
HTML-escaped before it goes into an HTML card (``esc``).
"""
from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

import theme

APP = Path(__file__).resolve().parent
PAGES = {"home": "views/home.py", "rx": "views/prescription.py", "regulator": "views/regulator.py",
         "explore": "views/explore.py", "about": "views/about.py"}

DISCLAIMER = ("Decision support and research only, not medical advice. A warning means a possible mix-up, not an "
              "error. Always confirm with your doctor or pharmacist; do not stop, switch or change any medicine "
              "on your own.")



def c(key: str) -> str:
    """Colour ``key`` of the current mode's palette (theme.PALETTES), for charts."""
    return theme.palette(theme.current())[key]


def tier_color(tier: str) -> str:
    """Bar colour of a risk tier in the current mode (risk colours are used only for risk tiers, always next
    to the tier name; styles.css: .ds-tier)."""
    return c(f"tier-bar-{str(tier).lower()}")

# small line icons (24x24, stroke = currentColor), drawn for this app
_ICONS = {
    "pill": '<path d="M10.5 3.5a4.95 4.95 0 0 1 7 7l-7 7a4.95 4.95 0 0 1-7-7z"/><path d="m7 7 7 7"/>',
    "alert": '<path d="M12 3 2.5 20h19z"/><path d="M12 10v4.5"/><circle cx="12" cy="17.2" r=".6"/>',
    "search": '<circle cx="10.5" cy="10.5" r="6.5"/><path d="m15.5 15.5 5 5"/>',
    "chart": '<path d="M4 20V4"/><path d="M4 20h16"/><path d="M8 16v-5"/><path d="M12 16V8"/><path d="M16 16v-3"/>',
    "shield": '<path d="M12 3 4.5 6v5.5c0 4.6 3.2 8 7.5 9.5 4.3-1.5 7.5-4.9 7.5-9.5V6z"/><path d="m9 12 2 2 4-4"/>',
    "layers": '<path d="m12 3 9 5-9 5-9-5z"/><path d="m3 13 9 5 9-5"/>',
    "copy": '<rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V5a1 1 0 0 0-1-1H5a1 1 0 0 0-1 1v10a1 1 0 0 0 1 1h3"/>',
    "building": '<path d="M4 21V5l8-2v18"/><path d="M12 9h8v12"/><path d="M7 8h2M7 12h2M7 16h2M15 13h2M15 17h2"/><path d="M2 21h20"/>',
    "doc": '<path d="M6 3h8l4 4v14H6z"/><path d="M14 3v4h4"/><path d="M9 12h6M9 16h6"/>',
    "wave": '<path d="M3 12h3l2-5 4 10 2-5h7"/>',
    "brain": '<circle cx="12" cy="12" r="8"/><path d="M12 4v16M4 12h16"/>',
    "bell": '<path d="M6 16V11a6 6 0 0 1 12 0v5l1.5 2h-15z"/><path d="M10 20a2 2 0 0 0 4 0"/>',
    "users": '<circle cx="9" cy="8" r="3.5"/><path d="M2.5 20c.5-3.6 3.2-5.5 6.5-5.5s6 1.9 6.5 5.5"/>'
             '<path d="M16 4.8a3.5 3.5 0 0 1 0 6.4"/><path d="M18 14.8c2 .7 3.2 2.4 3.5 5.2"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v5"/><circle cx="12" cy="7.8" r=".6"/>',
    "sparkle": '<path d="M12 3v4M12 17v4M3 12h4M17 12h4"/><path d="m7 7 2 2M15 15l2 2M17 7l-2 2M9 15l-2 2"/>',
}


def icon(name: str, size: int = 22) -> str:
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
            f'{_ICONS[name]}</svg>')


def esc(x) -> str:
    return html.escape(str(x if x is not None else ""))


@st.cache_resource
def _css() -> str:
    return (APP / "styles.css").read_text(encoding="utf-8")


def load_css() -> None:
    """Both colour sets (theme.css_variables) and the stylesheet; the mode itself is picked by theme.apply."""
    st.markdown(f"<style>{theme.css_variables()}{_css()}</style>", unsafe_allow_html=True)


def html_block(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def header() -> None:
    """Slim top bar: wordmark (links Home) on the left, page links and the light/dark toggle on the right;
    wraps on phones."""
    with st.container(key="topnav", horizontal=True, vertical_alignment="center", gap="small"):
        with st.container(key="nav_logo", width="content"):
            st.page_link(PAGES["home"], label="Dawa:blue[Safe]", icon=":material/health_and_safety:")
        st.space("stretch")
        st.page_link(PAGES["regulator"], label="Screen a brand name")
        st.page_link(PAGES["explore"], label="Explore the data")
        st.page_link(PAGES["about"], label="About & method")
        with st.container(key="nav_cta", width="content"):
            st.page_link(PAGES["rx"], label="Check a prescription")
        with st.container(key="nav_theme", width="content"):
            theme.toggle_button()
    html_block(f'<div class="ds-disclaimer">{esc(DISCLAIMER)}</div>')


def footer(mode: str = "local") -> None:
    ismp = ("The ISMP List of Confused Drug Names is used only in the local research version (licence); this "
            "public version uses the published Indian pairs." if mode == "deploy" else
            "ISMP List of Confused Drug Names and ISMP High-Alert Medications (internal research use only; "
            "lists are not shown or distributed).")
    html_block(f"""
<div class="ds-footer"><div class="grid">
  <div><h5>DawaSafe</h5>
    <p class="disc">{esc(DISCLAIMER)}</p>
    <p>Student research project, not a medical device.</p></div>
  <div><h5>Team</h5>
    <p>Ayush Agnihotri, Varad Bachal, Pankaj Bagul, Sampada Bhange</p>
    <p>Guide: Dr. Trupti Ghongade</p>
    <p>Vishwakarma Institute of Technology, Pune</p></div>
  <div><h5>Data credits</h5>
    <p>A-Z Medicine Dataset of India and 250k Medicines (Kaggle, Shudhanshu Singh); Indian Medicine Data
       (Kaggle, mohneesh7). Catalogue as of about 2022.</p>
    <p>Published Indian look-alike pairs: Medindia 2016, Wal 2010, Paramathma 2015, a hospital list, Lancet
       Regional Health Southeast Asia 2024.</p>
    <p>{esc(ismp)}</p></div>
</div><div class="bottom">Engineering Design and Innovation project, CSE (AI &amp; ML). Results are research
estimates; always confirm with your doctor or pharmacist.</div></div>""")


def section(pill: str, title: str, sub: str = "", pill_icon: str = "sparkle") -> None:
    """Centered section heading with a small pill badge above it."""
    html_block(f'<div class="ds-section"><span class="ds-pill">{icon(pill_icon, 16)} {esc(pill)}</span>'
               f'<h2>{esc(title)}</h2>' + (f'<p>{esc(sub)}</p>' if sub else "") + '</div>')


def page_title(pill: str, title: str, sub: str, pill_icon: str = "sparkle") -> None:
    html_block(f'<div class="ds-page-title"><span class="ds-pill">{icon(pill_icon, 16)} {esc(pill)}</span>'
               f'<h1>{esc(title)}</h1><p>{esc(sub)}</p></div>')


def kpi(label: str, value: str, expl: str, icon_name: str) -> str:
    return (f'<div class="ds-kpi"><div class="top"><span class="label">{esc(label)}</span>{icon(icon_name)}</div>'
            f'<div class="value">{esc(value)}</div><div class="expl">{esc(expl)}</div></div>')


def tier_badge(tier: str) -> str:
    t = str(tier or "")
    if not t:
        return '<span class="ds-tier none">Tier not rated</span>'
    return f'<span class="ds-tier {esc(t.lower())}">{esc(t)} risk</span>'


def nice_class(c: str) -> str:
    """'NEURO CNS' -> 'Neuro CNS' (short words are abbreviations)."""
    return " ".join(w if len(w) <= 3 else w.title() for w in str(c or "").split())


def chart_card(key: str, title: str, sub: str = ""):
    """A white card (keyed container) with a title; use as ``with chart_card(...):``."""
    c = st.container(key=f"chartcard_{key}")
    c.markdown(f'<div class="ds-chart-title">{esc(title)}</div>' + (f'<div class="ds-chart-sub">{esc(sub)}</div>'
                                                                       if sub else ""), unsafe_allow_html=True)
    return c


def style_fig(fig, height: int = 320, legend: bool = True):
    """One chart style for the current mode: Inter/system font, no gridline clutter, readable labels,
    transparent background (the card colour shows through), light or dark Plotly template, same palette."""
    dark = theme.current() == "dark"
    fig.update_layout(template="plotly_dark" if dark else "plotly_white",
                      height=height, margin=dict(l=8, r=8, t=8, b=8), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter, system-ui, Segoe UI, sans-serif",
                                                              size=13, color=c("heading")),
                      showlegend=legend, legend=dict(orientation="h", y=-0.18, x=0, title=None,
                                                     font=dict(color=c("text"))),
                      hoverlabel=dict(bgcolor=c("surface"), bordercolor=c("border"), font=dict(size=13, color=c("text"))),
                      bargap=0.35)
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=c("chart-axis"), title_font=dict(color=c("muted")),
                     tickfont=dict(color=c("muted")))
    fig.update_yaxes(showgrid=True, gridcolor=c("chart-grid"), zeroline=False, linecolor=c("chart-axis"),
                     title_font=dict(color=c("muted")), tickfont=dict(color=c("heading")))
    for a in fig.layout.annotations or ():
        a.font.color = a.font.color or c("muted")
    return fig
