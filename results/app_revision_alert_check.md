# App revision (2026-10-20): alert check before and after the Part A fixes

> **Update 2026-10-23:** the high-alert matching fix (`results/data_issues.md` rows 49–50: opioid combinations, paracetamol/acetaminophen spelling) changed some numbers quoted below. Current values and a before/after table: `results/paper/methods_notes.md` section 6a and `results/paper/results_summary.md`. This record is otherwise kept as written.

Typed into the prescription check (app settings: known confusions + possible confusions, Critical only, at most 2; plus brand-extension alerts after the fix). Catalogue: `app/artifacts/` (A-Z data, about 2022). "Before" is commit 3457378 (`phase-7`).

## Root cause of the Pan D bug

1. **The catalogue lists the product as "Pan-D Capsule PR".** The Phase 2 name parser keeps the release code written after the dosage form ("PR") in the variant. The brand unit is therefore `pan` + `d pr`. A typed or printed "Pan D" parses to `pan` + `d`, and no unit has that variant.
2. **Unknown variants fell back to the stem.** `AlertIndex.unit_info` returned the stem's main composition (Pan = pantoprazole) when the unit was not found, so the app showed "Contains: pantoprazole".
3. **No warning because of the alert policy.** For the missing unit, only the stem's cross-brand partners matched, and none of them is Critical. Brand-extension partners (Pan vs Pan-D) are Moderate tier, and the team's "possible confusion" policy shows Critical only, so they never appeared.
4. Written without a space, "PanD" was fuzzy-matched to a different brand, **Panda**.

The parser was not dropping the suffix: "Pan D", "Pan-D", "PAN-D", "Tab. Pan D 40" and "Pan D capsule" all parsed to variant `d`. The mismatch was between the written suffix and the catalogue's `d pr`.

## Fixes

- `AlertIndex.resolve_variant`: a written suffix is matched to a catalogue unit ignoring release codes (SR, PR, ER, MD, DT, ...) on both sides: `d` → `d pr`. If no unit matches, the medicine is shown as "<name> not found exactly in our data; closest: ..." with no composition.
- `BrandMatcher` splits a brand written together with its suffix ("PanD" → Pan + D) when the brand has a unit with that suffix. This step runs before the fuzzy match.
- A third alert type, **Brand extension**, covers other units of the same brand with different ingredients. One is shown per composition, up to 3 (`config/rx_alerts.json`: `max_extension_siblings`), most common first. Siblings with the same composition are never shown.
- For typed names, a typed dosage form ("Pan D capsule") is kept as a context clue.

## Before / after

| Input | Before: shown as, contains | Before: alerts | After: shown as, contains | After: alerts |
|---|---|---|---|---|
| Olvance | Olvance, olmesartan | Known: Oleanz | Olvance, olmesartan | Known: Oleanz. Extension: Olvance H (hydrochlorothiazide + olmesartan), Olvance M (metoprolol + olmesartan), Olvance AM (amlodipine + olmesartan) |
| Oleanz | Oleanz, olanzapine | Known: Olvance | Oleanz, olanzapine | Known: Olvance. Extension: Oleanz Plus (fluoxetine + olanzapine) |
| Pan | Pan, pantoprazole | none | Pan, pantoprazole | Extension: Pan D PR (domperidone + pantoprazole), Pan L SR (levosulpiride + pantoprazole), Pan IT SR (itopride + pantoprazole) |
| Pan D | **Pan D, pantoprazole (wrong)** | **none** | Pan D PR, domperidone + pantoprazole | Extension: Pan (pantoprazole), Pan L SR, Pan IT SR |
| PanD | **Panda** (another brand) | none | Pan D PR, domperidone + pantoprazole | as Pan D |
| Medzol | Medzol, midazolam | Possible: Midzol (midazolam), Medzole (domperidone + pantoprazole), both Critical | unchanged | unchanged |
| Dolo 650 | Dolo, paracetamol | none | Dolo, paracetamol | Extension: Dolo T (paracetamol + tramadol), Dolo MF (mefenamic acid + paracetamol), Dolo MR (nimesulide + tizanidine) |
| Telma | Telma, telmisartan | Known: Telma H, Telma AM | Telma, telmisartan | Known: Telma H, Telma AM. Extension: Telma CT (chlorthalidone + telmisartan), Telma MCT ER (chlorthalidone + metoprolol) |
| Telma H | Telma H, hydrochlorothiazide + telmisartan | Known: Telma AM | unchanged | Known: Telma AM. Extension: Telma (telmisartan), Telma CT, Telma MCT ER |
| Augmentin | Augmentin, amoxicillin + clavulanic acid | none | unchanged | none (all Augmentin units, e.g. Duo, DDS, ES, contain the same drugs) |

The other A1 inputs after the fix: Pan-D, PAN-D, "Tab. Pan D 40" and "Pan D capsule" give the same result as Pan D. Pan 40 gives the same result as Pan. Telma AM shows amlodipine + telmisartan, with a known confusion with Telma H and extensions Telma and Telma CT. Augmentin 625 Duo is the Duo unit, strength 625, with no alert. "Pan DSR" is not in the catalogue, so the app now says: "Pan DSR not found exactly in our data; closest: Pan HD SR, Pan D PR, Pan L SR". Before the fix it showed "pantoprazole".

Notes:
- **Medzol:** the A-Z catalogue has only the Themis midazolam product. The Lancet 2024 same-name case (Medzol = midazolam or pantoprazole) therefore cannot trigger the same-name warning. The pantoprazole product in the catalogue is "Medzole", and it is flagged as a Critical possible confusion.
- **Dolo MR** (nimesulide + tizanidine) is from a different manufacturer (Gujarat Liqui Pharmacaps). It is listed because the catalogue uses the same brand name.
- **Phase 5 effect:** the evaluation was re-run with the fix (`results/phase5_summary.md`, section 2). Brand matching improved slightly on hard OCR pages, and no figure under the current alert policy changed. Brand-extension alerts are off in the evaluation (`extensions=False`), so the Phase 5 alert policies stay as reported.

Sibling order uses the number of catalogue products per unit (most common first, then the shorter suffix). The exported Telma MCT ER composition (chlorthalidone + metoprolol, no telmisartan) is shown as it appears in the catalogue data.

## App wording fix found during the redesign

A *possible confusion* whose partner has the same ingredients (Medzol / Midzol, both midazolam) was called "a different medicine". It now says the partner "contains the same ingredient, possibly at a different strength".

# Revision 2026-10-21 (phase 7.1): brand extensions as notes, Medzol / Midzol wording

## Brand-extension alerts as "Check the suffix" notes

Team decision (alert fatigue): a brand-extension alert is a soft, informational note ("Check the suffix", neutral grey, no risk tier). It is **not** counted in "medicines with a warning". It is a full warning only when it is *escalated* (`dawasafe.rx.alerts.extension_escalation`):
- the extension adds a high-alert drug: one of the two products has an ISMP high-alert composition and the other does not, or their high-alert categories differ (the category name is not shown); or
- the two products are in different therapeutic classes (both classes known).

In the app, the notes for one medicine are grouped in a single "Check the suffix" box listing the other products and their ingredients. The medicine's status tag reads "Check the suffix" when it has notes and no warnings.

### Share of clean synthetic prescriptions with at least one warning

`scripts/phase7_alert_burden.py` → `results/phase7_alert_burden.csv`. Clean pages only (334; perfect text = the printed medicine lines, no OCR; PaddleOCR on the 34 clean benchmark pages). A warning = known confusion, possible confusion, escalated brand extension or same-name warning. Nothing was tuned on these pages.

| Clean pages | Pages | Extension alerts counted as warnings (app before) | **Notes not counted (app now)** | Phase 5 policy (no extension alerts) |
|---|---|---|---|---|
| Perfect text, all | 334 | 96.7% | **77.8%** | 69.5% |
| Perfect text, without a known Indian LASA brand | 152 | 92.8% | **51.3%** | 32.9% |
| Perfect text, with a known Indian LASA brand | 182 | 100% | 100% | 100% |
| PaddleOCR, all clean benchmark pages | 34 | 94.1% | **76.5%** | 73.5% |
| PaddleOCR, without a known Indian LASA brand | 14 | 85.7% | **42.9%** | 35.7% |

- 88.0% of clean pages (perfect text) show at least one note, 2.8 notes per page on average.
- Escalated extensions still appear on 31.4% of clean pages. Of the 172 escalated extension alerts on these pages, 151 are escalated because the therapeutic class differs, and 21 because a high-alert drug is added. Examples: Uvex / Uvex OZ, Acer / Acer D, Spasmonil / Spasmonil Forte. The class rule is the main remaining source of extension warnings. It is the team's rule and is left as decided.
- **Known gap (data issue 49):** opioid *combinations* such as Dolo-T (paracetamol + tramadol) are not flagged high-alert in our data, so their extension alerts stay notes unless the class differs. 1,132 of 1,549 opioid-containing units lack the flag. This is not fixed here because it would change the Phase 4 danger tiers; it is an open question for the team.
- Pages "without a known Indian LASA brand" hold only brands outside the Indian lists, so their warnings are an upper bound on false alarms, not a false-alarm rate (as in Phase 5).

### Phase 5 metrics are unchanged

The Phase 5 alert metrics (`results/phase5_rx_metrics.md`, `results/phase5_summary.md`) are computed with brand-extension alerts off (`extensions=False`), so neither the notes nor the escalated extension warnings are part of them. The extension rows above are app-only figures.

## Medzol / Midzol shown as Critical

- **Cause:** Medzol (Themis) is midazolam 1 mg injection and Midzol (Chandra Bhagat) is midazolam 5 mg and 10 mg injection. The composition relation is therefore *same ingredients, different dose* (danger 0.4, Moderate), not *same composition*. Midazolam is on the ISMP high-alert list, and the danger rule (`config/danger.json`: high-alert when the compositions differ) counts a dose difference as different, so the pair is Critical (danger 1.0).
- **Team decision:** keep the rule, because a strength mix-up of a high-alert drug can cause serious harm. The app now says so: "Same drug, different strength (1 mg vs 5/10 mg). High-alert medicine: a strength mix-up can cause serious harm." For a same-ingredient partner that is not high-alert, the wording is "Same drug, different strength (…)".
- **Same-composition pairs shown as Critical or High: 0.** Checked on all 9,585,945 audit candidate pairs: all 645,781 same-composition pairs are Low (danger 0.1). They are also left out of the alert index (`scripts/phase5_build_alert_index.py`), so the app never shows one.
- **Same ingredients, different dose, made Critical by the high-alert rule:**

| Where | Different ingredients | Same ingredients, different dose | Critical total |
|---|---|---|---|
| Market audit, brand-name pairs, declared threshold | 268,797 | **15,715** | 284,512 |
| Market audit, brand-name pairs, strict cut-off 0.9 | 6,428 | **1,332** | 7,760 |
| Market audit, generic-named pairs, declared threshold | 3,854 | 107 | 3,961 |
| App alert index (partner rows, both directions, top 5 per brand) | 15,696 | **5,728** | 21,424 |

  Source: `results/rq4_critical_split.csv` and the "Critical tier" section of `results/audit_report.md` (re-run 2026-10-21; all other audit tables and figures are byte-identical to the Phase 4 run). The headline numbers do not change.
