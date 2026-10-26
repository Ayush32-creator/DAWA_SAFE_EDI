"""Screenshots of every app page for the report and paper (Phase 7 app revision; light/dark 2026-10-24).

Starts nothing itself: run the app first (streamlit run app/streamlit_app.py --server.headless true),
then:  python scripts/phase7_screenshots.py --theme light|dark [--system light|dark]
                                            [--url http://localhost:8501] [--out results/app_screenshots/<theme>]
Needs Playwright with Chromium (pip install playwright; python -m playwright install chromium).

--theme sets the app's mode through the URL parameter (?theme=), as the toggle does. --system is the
browser's colour-scheme preference (default light), so --theme dark --system light shows the case where
the user has overridden the system setting (Streamlit's native widgets are then light underneath).

Pages: home, prescription check (photo-upload view, and typed names with results), regulator mode with a
screened name, explore (with the top-25 table opened), about; desktop width 1366 px and phone width 390 px.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
TYPED = "Olvance 20mg\nTab. Pan D\nTelma H\nMedzol\nAbolin\nDolo 650\nDollo 650"   # Abolin: same name, two companies


def settle(page, ms: int = 2500) -> None:
    page.wait_for_load_state("networkidle")
    page.wait_for_selector("text=Student research project, not a medical device", timeout=300_000)   # footer: the page has finished
    page.wait_for_function("() => !document.querySelector('[data-testid=\"stStatusWidget\"]')"
                           " || document.querySelector('[data-testid=\"stStatusWidget\"]').innerText === ''",
                           timeout=180_000)
    page.wait_for_timeout(ms)


def shoot(page, out: Path, name: str) -> None:
    """Full-page shot: Streamlit scrolls an inner container, so the viewport is grown to the content first."""
    vp = page.viewport_size
    h = page.evaluate("() => Math.max(...['[data-testid=\"stMain\"]', '[data-testid=\"stAppViewContainer\"]', 'body']"
                      ".map(s => document.querySelector(s)).filter(Boolean).map(e => e.scrollHeight))")
    page.set_viewport_size({"width": vp["width"], "height": int(h) + 40})
    page.wait_for_timeout(1500)
    page.screenshot(path=str(out / f"{name}.png"), full_page=True)
    page.set_viewport_size(vp)
    print("saved", name, h)


def main(url: str, out: Path, theme: str, system: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    q = f"?theme={theme}"
    with sync_playwright() as p:
        b = p.chromium.launch()
        for width, height, suffix in [(1366, 900, ""), (390, 844, "_mobile")]:
            ctx = b.new_context(viewport={"width": width, "height": height}, device_scale_factor=1,
                                color_scheme=system)
            page = ctx.new_page()
            page.goto(url + "/" + q, timeout=180_000)
            page.wait_for_selector("text=What would you like to check?", timeout=180_000)
            settle(page, 4000)
            shoot(page, out, f"01_home{suffix}")

            page.goto(f"{url}/check-prescription{q}", timeout=180_000)
            page.wait_for_selector("textarea", timeout=180_000)
            page.get_by_role("radio", name="Upload a photo").click()
            page.wait_for_selector("[data-testid='stFileUploaderDropzone']", timeout=180_000)
            settle(page)
            shoot(page, out, f"02a_prescription_upload{suffix}")
            page.get_by_role("radio", name="Type brand names").click()
            page.wait_for_selector("textarea", timeout=180_000)
            page.fill("textarea", TYPED)
            page.get_by_role("button", name="Check names").click()
            page.wait_for_selector("text=with a warning", timeout=180_000)
            page.wait_for_selector("text=Check another prescription", timeout=300_000)
            settle(page)
            shoot(page, out, f"02_prescription_results{suffix}")

            page.goto(f"{url}/check-brand-name{q}", timeout=180_000)
            page.wait_for_selector("input[aria-label='Proposed brand name']", timeout=180_000)
            page.fill("input[aria-label='Proposed brand name']", "Olvanse")
            page.fill("input[aria-label='Intended ingredients (optional)']", "olmesartan medoxomil")
            page.keyboard.press("Tab")
            page.get_by_role("button", name="Screen name").click()
            page.wait_for_selector("text=Existing brands, closest first", timeout=300_000)
            page.wait_for_selector("text=Download as CSV", timeout=300_000)
            settle(page, 5000)
            shoot(page, out, f"03_regulator{suffix}")

            page.goto(f"{url}/explore{q}", timeout=180_000)
            page.wait_for_selector("text=Find pairs", timeout=180_000)
            page.get_by_text("Top 25 highest-risk brand-name pairs").click()
            settle(page, 4000)
            shoot(page, out, f"04_explore{suffix}")

            page.goto(f"{url}/about{q}", timeout=180_000)
            page.wait_for_selector("text=How the model works", timeout=180_000)
            settle(page)
            shoot(page, out, f"05_about{suffix}")
            ctx.close()
        b.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8501")
    ap.add_argument("--theme", choices=["light", "dark"], default="light")
    ap.add_argument("--system", choices=["light", "dark"], default="light")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    main(a.url.rstrip("/"), Path(a.out or ROOT / "results" / "app_screenshots" / a.theme), a.theme, a.system)
