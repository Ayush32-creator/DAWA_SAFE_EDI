# App revision before Phase 8 (2026-10-20)

> **Update 2026-10-23:** the high-alert matching fix (`results/data_issues.md` rows 49–50: opioid combinations, paracetamol/acetaminophen spelling) changed some numbers quoted below. Current values and a before/after table: `results/paper/methods_notes.md` section 6a and `results/paper/results_summary.md`. This record is otherwise kept as written.

## Part A: bugs (commit fda1ab0)

See `results/app_revision_alert_check.md` for the Pan D root cause, the fixes and the before/after alert table.

## Part B: structure and redesign

| Request | Done |
|---|---|
| B1 structure | `st.navigation(position="hidden")` + `st.page_link` / `st.switch_page` (Streamlit 1.66.0, pinned in `app/requirements.txt`). Pages in `app/views/`: Home, Check a prescription, Check a new brand name, Explore the data, About & method. A slim top bar on every page holds the wordmark (links to Home) and text links. It wraps on phones. No tab bar and no sidebar. |
| B2 home | Hero with the Olvance / Oleanz name cards, two action cards with buttons, four cited facts (CLAUDE.md section 2 only), four headline cards read from `app/artifacts/audit_tables` (not hard-coded), three charts (tiers, top classes, brand extensions), a "See all data" button, a 4-step "How it works" strip, and a footer with the disclaimer, team and data credits. |
| B3 results | One card per medicine (Contains, Class, Used for). Nested cards for each known confusion, possible confusion, brand extension and same-name warning, each with the partner's Contains, Class and Used for, its tier, plain-English reasons and the comparison line ending "confirm with your doctor or pharmacist before taking it". A missing use reads "Use not available in our data". Buttons: "Check another prescription", "Screen a new brand name". |
| B4 | Strip-check placeholder removed. The strip check is listed under future work on the About page. |
| B5 | Theme in `.streamlit/config.toml`; styles in `app/styles.css`, loaded once (`ui.load_css`). Inter comes from Google Fonts with a system-font fallback offline. Streamlit's menu, footer, Deploy button and sidebar are hidden. Risk colours are used only for tiers, always with the tier name. Plotly charts share one style (`ui.style_fig`). All data loading is cached. OCR spinner text: "Reading your prescription… about 1 minute with PaddleOCR". The disclaimer is shown under the header and in the footer on every page. |
| B6 | `scripts/phase7_screenshots.py` (Playwright) saved 7 screenshots to `results/app_screenshots/`. I reviewed them and fixed the problems found (below). |

### Design references (app/design_refs/), visual style only

No logos, brand names or text were copied.

| Screenshot | Elements taken |
|---|---|
| 233623 (landing hero) | White pill-shaped top bar with the wordmark on the left and text links on the right, plus one filled pill button as the main call to action. Two-tone wordmark ("Dawa" dark, "Safe" blue) with a round blue icon. Blue gradient hero with a soft light glow. Small translucent pill badge above a very large, tight, bold centred headline, then a lighter subtitle and white pill buttons. |
| 233645 (dashboard) | Explore page layout: a row of four KPI cards (title top-left, small blue line icon top-right, large number, one-line grey explanation), then white rounded chart cards side by side with a title and subtitle, then a full-width table card. Light grey-blue page background with white cards. No sidebar, as required. |
| 233702 (problems section) | Section headings: a small outlined pill badge with an icon, then a large centred heading and a short grey subtitle. Fact cards are white with a thin border and generous padding. |
| 233752 (benefits cards) | Cards with a blue circular icon, a bold title and a grey description, as used for the two action cards and the About cards. Rounded 16–18 px corners with a soft shadow. |
| notes.txt | Dashboard kept to what the app needs: the existing audit tables, with no extra charts. The home page explains the problem and then offers buttons to the prescription check and the brand-name check. |

Colour: the references are a bright royal blue. The request asked for a calm deep teal or navy. I used a deep royal blue (#1D4ED8) with navy text, as a middle ground close to the references.

### Problems found in the screenshots and fixed

- The exported app data had not been refreshed after Part A, so units had no use or product counts. Re-exported, and the A3 table updated: Telma siblings are now Telma CT and Telma MCT ER.
- A possible confusion with the *same* ingredient (Medzol / Midzol, both midazolam) was called "a different medicine". The wording now says so correctly, with a test.
- Known-confusion partners showed "Tier not rated" (no model score). They now get the danger tier of the two compositions (`config/danger.json` rules), because the confusion itself is documented.
- Class names were mis-capitalised ("Neuro Cns"). Chart labels were clipped or squeezed. KPI and fact cards had uneven heights. The text box was too short. The "vs" chip and the nav bar wrapped badly on phones. A heading anchor icon appeared. The confusion-type numbers had no thousands separators.
- One hero sentence claimed the two names were "one letter-shape away". That was not accurate, so it was reworded.

### Not done / open

- ~~The Google Fonts request needs internet.~~ Fixed in 7.1: Inter is bundled.
- ~~The "39%" survey fact has no full reference.~~ Removed from the app in 7.1 until the team gives the reference.
- `app/design_refs/` (third-party website screenshots) is left untracked and not committed.

## Revision 7.1 (2026-10-21, tag `phase-7.1`)

| Request | Done |
|---|---|
| Alert fatigue | Brand extensions are a neutral "Check the suffix" note (no tier, not counted in "medicines with a warning"), grouped in one box per medicine. Full warning only when the extension adds a high-alert drug or is in a different therapeutic class (`extension_escalation`). Share of clean synthetic pages with at least one warning: 96.7% with extension alerts counted vs 77.8% with notes not counted (perfect text; Phase 5 policy without extensions 69.5%). Details: `results/app_revision_alert_check.md`. Phase 5 metrics leave extension alerts out (`extensions=False`), stated in `results/phase5_summary.md`. |
| Medzol / Midzol Critical | Not a same-composition pair: midazolam 1 mg vs 5/10 mg, so "same ingredients, different dose", made Critical by the high-alert rule. Team decision: rule kept. The app now says "Same drug, different strength (1 mg vs 5/10 mg). High-alert medicine: a strength mix-up can cause serious harm." Same-composition pairs shown as Critical or High: 0. The Critical tier is split into different ingredients vs dose only in `results/audit_report.md` and `results/rq4_critical_split.csv`. |
| 39% fact | Removed from the Home page (three facts remain). |
| Font | Inter variable font (latin + latin-ext, OFL 1.1, Fontsource 5.2.5) in `app/static/fonts/`, loaded with `[[theme.fontFaces]]` and static serving. No request to Google Fonts. |
| Phase 5 numbers | The OCR comparison now uses the checker's matching, so both Phase 5 tables give PaddleOCR hard 0.980. |
