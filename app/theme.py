"""Light / dark mode for the DawaSafe app.

Approach (Streamlit 1.66):
- Streamlit cannot switch its theme from Python: ``st.context.theme`` is read-only and the theme menu
  stores the user's choice in the browser (localStorage, per page path). So the app keeps its own choice.
- ``.streamlit/config.toml`` defines both ``[theme.light]`` and ``[theme.dark]``. Streamlit's own widgets
  (inputs, menus, dataframes) then follow the user's *system* setting by themselves, and
  ``st.context.theme.type`` reports it, which is how the default "follow the system" is detected.
- All page colours are CSS variables (``--ds-*``) generated from ``PALETTES`` below and used by
  app/styles.css. ``css_variables`` writes the light set on ``:root`` and the dark set on
  ``:root:has(.ds-theme-dark)``; ``apply`` puts a hidden marker element (``ds-theme-dark`` or
  ``ds-theme-light``) on every page. When no system preference is known yet, the marker is
  ``ds-theme-system`` and a ``prefers-color-scheme`` media query decides.
- When the chosen mode differs from Streamlit's native one (the user overrode the system setting),
  the widget overrides in styles.css restyle Streamlit's widgets; dataframes are drawn on a canvas
  that CSS cannot recolour, so they get a colour-inverting filter (marker ``ds-native-mismatch``).

State: the explicit choice is kept in ``st.session_state[STATE_KEY]`` (survives page changes and reruns)
and mirrored in the URL query parameter ``?theme=light|dark`` (survives a browser refresh). No choice
-> follow the system setting -> light if that is unknown.
"""
from __future__ import annotations

import re

MODES = ("light", "dark")
QUERY_KEY = "theme"
STATE_KEY = "ds_theme"            # explicit choice: "light" | "dark" (absent = follow the system)
EFFECTIVE_KEY = "ds_theme_effective"

# One palette per mode. Keys become CSS variables --ds-<key with _ -> ->. Text pairs are checked for
# WCAG AA contrast in tests/test_theme.py. Keep the Streamlit colours in .streamlit/config.toml in sync
# (bg, secondary bg, text, border, primary).
PALETTES: dict[str, dict[str, str]] = {
    "light": {
        "bg": "#F5F7FB", "surface": "#FFFFFF", "surface-2": "#F8FAFC", "surface-3": "#EEF2F7",
        "input-bg": "#FFFFFF", "secondary-bg": "#EEF2F8",
        "text": "#1E293B", "heading": "#0F172A", "muted": "#5B6B82", "border": "#E2E8F0",
        "primary": "#1D4ED8", "primary-hover": "#2563EB", "primary-text": "#1D4ED8", "primary-soft": "#EAF1FF",
        "on-primary": "#FFFFFF",
        "shadow": "0 1px 2px rgba(15, 23, 42, .04), 0 4px 16px rgba(15, 23, 42, .06)",
        "shadow-strong": "0 10px 30px rgba(15, 23, 42, .18)",
        "critical": "#B91C1C", "critical-bg": "#FEE2E2", "high": "#C2410C", "high-bg": "#FFEDD5",
        "moderate": "#8A5A06", "moderate-bg": "#FEF3C7", "low": "#15803D", "low-bg": "#DCFCE7",
        "neutral-text": "#334155", "neutral-bg": "#EEF2F7",
        "note-text": "#713F12", "note-bg": "#FEF3C7",
        "info-text": "#1E3A8A", "info-bg": "#EAF1FF", "warn-text": "#713F12", "warn-bg": "#FEF3C7",
        "error-text": "#7F1D1D", "error-bg": "#FEE2E2", "success-text": "#14532D", "success-bg": "#DCFCE7",
        "disclaimer-text": "#7F1D1D", "disclaimer-bg": "#FEF2F2", "disclaimer-border": "#FECACA",
        "partner-bg": "#FBFCFE", "partner-known-bg": "#FFFBFB", "partner-ext-bg": "#FFFDF7",
        "partner-same-bg": "#FFFCF8", "partner-note-bg": "#F8FAFC", "partner-note-border": "#94A3B8",
        "footer-bg": "#0F172A", "footer-text": "#CBD5E1", "footer-head": "#FFFFFF", "footer-disc": "#FECACA",
        "footer-line": "#1E293B", "footer-bottom": "#94A3B8",
        "hero-1": "#1D4ED8", "hero-2": "#2563EB", "hero-3": "#60A5FA", "hero-glow": "#93C5FD",
        "hero-text": "#FFFFFF", "hero-sub": "#EFF6FF", "hero-note": "#DBEAFE",
        "hero-pill-bg": "rgba(255, 255, 255, .18)", "hero-pill-border": "rgba(255, 255, 255, .35)",
        "hero-vs-bg": "rgba(15, 23, 42, .25)", "hero-card": "#FFFFFF", "hero-card-text": "#0F172A",
        "hero-btn-bg": "#FFFFFF", "hero-btn-text": "#1D4ED8",
        "action-end": "#EAF1FF",
        "chart-grid": "#EEF2F7", "chart-axis": "#E2E8F0", "chart-primary": "#1D4ED8",
        "tier-bar-critical": "#B91C1C", "tier-bar-high": "#EA580C", "tier-bar-moderate": "#D97706",
        "tier-bar-low": "#16A34A",
        "scrim": "rgba(15, 23, 42, .5)",
    },
    "dark": {
        "bg": "#0B1220", "surface": "#111A2E", "surface-2": "#152036", "surface-3": "#1C2940",
        "input-bg": "#0F1829", "secondary-bg": "#172238",
        "text": "#E2E8F0", "heading": "#F8FAFC", "muted": "#9AA8BD", "border": "#26334D",
        "primary": "#2563EB", "primary-hover": "#3B82F6", "primary-text": "#8AB4FF", "primary-soft": "#172B52",
        "on-primary": "#FFFFFF",
        "shadow": "0 1px 2px rgba(0, 0, 0, .35), 0 8px 24px rgba(0, 0, 0, .25)",
        "shadow-strong": "0 12px 32px rgba(0, 0, 0, .45)",
        "critical": "#FCA5A5", "critical-bg": "#3B1820", "high": "#FDBA74", "high-bg": "#3A2213",
        "moderate": "#FCD34D", "moderate-bg": "#33290E", "low": "#86EFAC", "low-bg": "#12301F",
        "neutral-text": "#CBD5E1", "neutral-bg": "#1C2940",
        "note-text": "#FDE68A", "note-bg": "#33290F",
        "info-text": "#BFDBFE", "info-bg": "#152A4F", "warn-text": "#FDE68A", "warn-bg": "#33290F",
        "error-text": "#FECACA", "error-bg": "#3B1820", "success-text": "#BBF7D0", "success-bg": "#12301F",
        "disclaimer-text": "#FECACA", "disclaimer-bg": "#2A1219", "disclaimer-border": "#5B1D27",
        "partner-bg": "#131D32", "partner-known-bg": "#1D1626", "partner-ext-bg": "#1C1C1E",
        "partner-same-bg": "#1E1A1C", "partner-note-bg": "#141E32", "partner-note-border": "#64748B",
        "footer-bg": "#070C17", "footer-text": "#CBD5E1", "footer-head": "#F8FAFC", "footer-disc": "#FCA5A5",
        "footer-line": "#1E293B", "footer-bottom": "#94A3B8",
        "hero-1": "#172554", "hero-2": "#1E3A8A", "hero-3": "#1D4ED8", "hero-glow": "#3B82F6",
        "hero-text": "#FFFFFF", "hero-sub": "#DBEAFE", "hero-note": "#BFDBFE",
        "hero-pill-bg": "rgba(255, 255, 255, .10)", "hero-pill-border": "rgba(255, 255, 255, .22)",
        "hero-vs-bg": "rgba(255, 255, 255, .14)", "hero-card": "#111A2E", "hero-card-text": "#F8FAFC",
        "hero-btn-bg": "#F8FAFC", "hero-btn-text": "#1E3A8A",
        "action-end": "#15264A",
        "chart-grid": "#1E2A40", "chart-axis": "#26334D", "chart-primary": "#60A5FA",
        "tier-bar-critical": "#EF4444", "tier-bar-high": "#F97316", "tier-bar-moderate": "#F59E0B",
        "tier-bar-low": "#22C55E",
        "scrim": "rgba(0, 0, 0, .6)",
    },
}

# text colour / background pairs that must reach WCAG AA (4.5:1) in both modes (tests/test_theme.py)
CONTRAST_PAIRS = [
    ("text", "surface"), ("text", "bg"), ("heading", "bg"), ("muted", "surface"), ("muted", "bg"),
    ("primary-text", "surface"), ("primary-text", "bg"), ("on-primary", "primary"), ("primary-text", "primary-soft"),
    ("critical", "critical-bg"), ("high", "high-bg"), ("moderate", "moderate-bg"), ("low", "low-bg"),
    ("neutral-text", "neutral-bg"), ("note-text", "note-bg"), ("info-text", "info-bg"), ("warn-text", "warn-bg"),
    ("error-text", "error-bg"), ("success-text", "success-bg"), ("disclaimer-text", "disclaimer-bg"),
    ("footer-text", "footer-bg"), ("footer-disc", "footer-bg"), ("footer-bottom", "footer-bg"),
    ("hero-text", "hero-2"), ("hero-sub", "hero-2"), ("hero-card-text", "hero-card"), ("hero-btn-text", "hero-btn-bg"),
    ("text", "partner-bg"), ("text", "partner-known-bg"), ("text", "partner-ext-bg"), ("text", "partner-same-bg"),
    ("text", "partner-note-bg"), ("muted", "partner-note-bg"), ("text", "input-bg"), ("muted", "input-bg"),
]


def resolve(choice: str | None, query: str | None, system: str | None) -> tuple[str, str]:
    """(mode, source): the explicit session choice wins, then the URL parameter, then the system setting.

    ``source`` is "session", "url" or "system"; an unknown or missing system setting gives light.
    """
    for value, source in ((choice, "session"), (query, "url")):
        v = str(value or "").strip().lower()
        if v in MODES:
            return v, source
    return ("dark" if str(system or "").lower() == "dark" else "light"), "system"


def other(mode: str) -> str:
    return "light" if mode == "dark" else "dark"


def toggle_label(mode: str) -> tuple[str, str]:
    """(material icon, tooltip) of the toggle shown in ``mode``: a sun in dark mode, a moon in light mode."""
    return (":material/light_mode:", "Switch to light mode") if mode == "dark" else \
        (":material/dark_mode:", "Switch to dark mode")


def palette(mode: str) -> dict[str, str]:
    return PALETTES["dark" if mode == "dark" else "light"]


def _block(p: dict[str, str]) -> str:
    return "".join(f"--ds-{k}: {v}; " for k, v in p.items())


def css_variables() -> str:
    """CSS for both variable sets: light on :root, dark when the page carries the dark marker (or, while
    the system setting is still unknown, when the browser prefers dark)."""
    light, dark = _block(PALETTES["light"]), _block(PALETTES["dark"])
    return (f":root {{ {light}color-scheme: light; }}\n"
            f":root:has(.ds-theme-dark) {{ {dark}color-scheme: dark; }}\n"
            f"@media (prefers-color-scheme: dark) {{ :root:has(.ds-theme-system) {{ {dark}color-scheme: dark; }} }}\n")


def marker_classes(mode: str, source: str, system: str | None) -> list[str]:
    """Classes of the hidden marker element for this run."""
    if source == "system" and system not in MODES:
        cls = ["ds-theme-system"]
    else:
        cls = [f"ds-theme-{mode}"]
    native = system if system in MODES else None
    if native and native != mode:
        cls.append("ds-native-mismatch")
    return cls


def hex_to_rgb(c: str) -> tuple[float, float, float]:
    c = c.lstrip("#")
    return tuple(int(c[i:i + 2], 16) / 255 for i in (0, 2, 4))


def contrast(fg: str, bg: str) -> float:
    """WCAG 2 contrast ratio of two opaque hex colours."""
    def lum(c):
        ch = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in hex_to_rgb(c)]
        return 0.2126 * ch[0] + 0.7152 * ch[1] + 0.0722 * ch[2]
    a, b = sorted((lum(fg), lum(bg)), reverse=True)
    return (a + 0.05) / (b + 0.05)


def is_hex(c: str) -> bool:
    return bool(re.fullmatch(r"#[0-9A-Fa-f]{6}", c))


# ---------------------------------------------------------------- Streamlit side
def current() -> str:
    """Effective mode of this run (set by ``apply``); light before that."""
    import streamlit as st
    return st.session_state.get(EFFECTIVE_KEY, "light")


def _set(mode: str) -> None:
    import streamlit as st
    st.session_state[STATE_KEY] = mode
    st.query_params[QUERY_KEY] = mode


def apply() -> str:
    """Work out the mode for this run, keep it in session state and the URL, and emit the marker.

    Call once per run, before the page content (streamlit_app.py)."""
    import streamlit as st
    system = getattr(st.context.theme, "type", None)
    mode, source = resolve(st.session_state.get(STATE_KEY), st.query_params.get(QUERY_KEY), system)
    if source == "url":
        st.session_state[STATE_KEY] = mode            # adopt a choice carried in the URL (refresh, shared link)
    if source != "system" and st.query_params.get(QUERY_KEY) != mode:
        st.query_params[QUERY_KEY] = mode             # page links drop query parameters: put it back
    st.session_state[EFFECTIVE_KEY] = mode
    st.markdown(f'<div class="ds-theme-marker {" ".join(marker_classes(mode, source, system))}"></div>',
                unsafe_allow_html=True)
    return mode


def toggle_button() -> None:
    """Sun / moon icon button (right end of the top bar)."""
    import streamlit as st
    mode = current()
    icon, tip = toggle_label(mode)
    st.button(icon, key="theme_toggle", help=tip, type="tertiary", on_click=_set, args=(other(mode),))
