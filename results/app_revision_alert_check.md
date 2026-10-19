# App revision (2026-10-20): alert check before and after the Part A fixes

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
