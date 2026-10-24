"""Light/dark mode: state logic, palettes (WCAG AA), CSS variables, config sync (app/theme.py)."""
import re
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import theme  # noqa: E402


def test_resolve_priority_session_then_url_then_system():
    assert theme.resolve("dark", "light", "light") == ("dark", "session")
    assert theme.resolve(None, "dark", "light") == ("dark", "url")
    assert theme.resolve(None, None, "dark") == ("dark", "system")
    assert theme.resolve(None, None, "light") == ("light", "system")


def test_resolve_defaults_to_light_and_ignores_bad_values():
    assert theme.resolve(None, None, None) == ("light", "system")          # system preference unknown
    assert theme.resolve("purple", "blue", None) == ("light", "system")    # invalid values are ignored
    assert theme.resolve("", " DARK ", None) == ("dark", "url")            # case and spaces tolerated


def test_toggle_shows_sun_in_dark_and_moon_in_light():
    assert theme.toggle_label("dark") == (":material/light_mode:", "Switch to light mode")
    assert theme.toggle_label("light") == (":material/dark_mode:", "Switch to dark mode")
    assert theme.other("dark") == "light" and theme.other("light") == "dark"


def test_marker_classes():
    assert theme.marker_classes("dark", "system", "dark") == ["ds-theme-dark"]
    assert theme.marker_classes("light", "system", None) == ["ds-theme-system"]   # let the CSS media query decide
    # explicit choice against the system setting: widgets and dataframes need the override
    assert theme.marker_classes("dark", "session", "light") == ["ds-theme-dark", "ds-native-mismatch"]
    assert theme.marker_classes("light", "url", "dark") == ["ds-theme-light", "ds-native-mismatch"]
    assert theme.marker_classes("dark", "session", None) == ["ds-theme-dark"]


@pytest.mark.parametrize("mode", theme.MODES)
def test_text_contrast_is_wcag_aa(mode):
    p = theme.PALETTES[mode]
    low = [(a, b, round(theme.contrast(p[a], p[b]), 2)) for a, b in theme.CONTRAST_PAIRS
           if theme.contrast(p[a], p[b]) < 4.5]
    assert not low, low


def test_contrast_formula():
    assert round(theme.contrast("#000000", "#FFFFFF"), 1) == 21.0
    assert theme.contrast("#777777", "#777777") == 1.0


def test_palettes_have_the_same_keys_and_valid_colours():
    light, dark = theme.PALETTES["light"], theme.PALETTES["dark"]
    assert light.keys() == dark.keys()
    for p in (light, dark):
        for k, v in p.items():
            assert theme.is_hex(v) or v.startswith(("rgba(", "0 ")), (k, v)


def test_dark_mode_is_navy_not_black_and_cards_are_lighter():
    d = theme.PALETTES["dark"]
    assert d["bg"].upper() not in ("#000000", "#000")
    lum = lambda c: sum(theme.hex_to_rgb(c))  # noqa: E731
    assert lum(d["surface"]) > lum(d["bg"])               # cards slightly lighter than the page
    r, g, b = theme.hex_to_rgb(d["bg"])
    assert b > r and b > g                                # a blue (navy) tint


def test_css_uses_only_defined_variables_and_no_colour_values():
    css = (ROOT / "app" / "styles.css").read_text(encoding="utf-8")
    used = set(re.findall(r"var\(--ds-([a-z0-9-]+)\)", css))
    missing = used - set(theme.PALETTES["light"])
    assert not missing, missing
    body = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    assert not re.findall(r"#[0-9A-Fa-f]{3,8}\b", body)
    assert not re.findall(r"rgba?\(", body)


def test_css_variables_define_both_modes():
    css = theme.css_variables()
    assert ":root {" in css and ":root:has(.ds-theme-dark)" in css and "prefers-color-scheme: dark" in css
    for k, v in theme.PALETTES["dark"].items():
        assert f"--ds-{k}: {v};" in css


def test_no_hard_coded_colours_in_app_python():
    for f in [*(ROOT / "app").glob("*.py"), *(ROOT / "app" / "views").glob("*.py")]:
        if f.name == "theme.py":
            continue
        hits = re.findall(r"#[0-9A-Fa-f]{6}\b", f.read_text(encoding="utf-8"))
        assert not hits, (f.name, hits)


def test_streamlit_config_matches_the_palettes():
    cfg = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))["theme"]
    for mode in theme.MODES:
        p, c = theme.PALETTES[mode], cfg[mode]
        assert c["backgroundColor"].upper() == p["bg"].upper()
        assert c["secondaryBackgroundColor"].upper() == p["secondary-bg"].upper()
        assert c["borderColor"].upper() == p["border"].upper()
    assert "base" not in cfg            # base would pin one mode; both sections let Streamlit follow the system


@pytest.mark.skipif(not (ROOT / "app" / "artifacts" / "manifest.json").exists(), reason="app artifacts not exported")
def test_toggle_switches_mode_keeps_it_across_pages_and_in_the_url():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=300)
    at.run()
    assert not at.exception, at.exception
    assert at.session_state[theme.EFFECTIVE_KEY] == "light"           # no choice, system unknown -> light
    btn = at.button(key="theme_toggle")
    assert btn.help == "Switch to dark mode"
    btn.click().run()
    assert at.session_state[theme.STATE_KEY] == "dark"
    assert at.session_state[theme.EFFECTIVE_KEY] == "dark"
    assert at.query_params[theme.QUERY_KEY] == "dark"
    assert at.button(key="theme_toggle").help == "Switch to light mode"
    at.switch_page("views/explore.py").run()
    assert not at.exception, at.exception
    assert at.session_state[theme.EFFECTIVE_KEY] == "dark"            # kept when moving between pages
    assert at.query_params[theme.QUERY_KEY] == "dark"


@pytest.mark.skipif(not (ROOT / "app" / "artifacts" / "manifest.json").exists(), reason="app artifacts not exported")
def test_url_parameter_restores_the_mode_after_a_refresh():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=300)
    at.query_params[theme.QUERY_KEY] = "dark"
    at.run()
    assert not at.exception, at.exception
    assert at.session_state[theme.EFFECTIVE_KEY] == "dark"
    assert at.session_state[theme.STATE_KEY] == "dark"
