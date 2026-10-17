"""Phase 6, step 1: pairs for the pharmacist rating form (~200, stratified by score).

Pool: brand-name pairs from the market audit (data/processed/audit_pair_scores.parquet) with
- different stems (no brand extensions: identical stems are trivially similar),
- different compositions (the audit's question),
- no generic-named product (dawasafe.risk.audit_filters; team decision 2026-10-18),
- no stem of an Indian test brand (keeps the rating independent of the RQ2 test set).

Strata (B LightGBM audit score; Critical = high-alert danger and confusable):
    high      score >= 0.9                    N_HIGH
    medium    0.5 <= score < 0.9              N_MEDIUM
    low       score < 0.5                     N_LOW
    critical  Critical tier (any score >= the audit threshold), not already drawn   N_CRITICAL
Each brand stem appears at most once in the form. Order and A/B sides are shuffled (seed 42);
scores, compositions and strata are only in the hidden key.

Output: results/phase6/pharmacist_form_pairs.csv           pair_id, brand_a, brand_b (what raters see)
        results/phase6/pharmacist_form_instructions.md     instructions and rating scale
        data/validation/pharmacist_form_key.csv            hidden key (gitignored: scores, compositions, strata)
        data/validation/pharmacist_rating_form.xlsx        rating sheet with dropdowns (gitignored, *.xlsx)

Run:  python scripts/phase6_form_pairs.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from dawasafe.models.evaluate import test_units
from dawasafe.risk.audit_filters import generic_named
from dawasafe.risk.danger import danger_levels, load_config
from dawasafe.utils import paths

SEED = 42
N_HIGH, N_MEDIUM, N_LOW, N_CRITICAL = 55, 55, 55, 35
OUT = paths.RESULTS / "phase6"
KEY_DIR = paths.DATA / "validation"
RATINGS = ["Yes", "No", "Unsure"]


def main() -> None:
    rng = np.random.default_rng(SEED)
    cfg = load_config()
    sc = json.loads((paths.ROOT / "models" / "phase4_audit_scorers.json").read_text(encoding="utf-8"))
    thr = sc["main"]["threshold"]
    d = pd.read_parquet(paths.PROCESSED / "audit_pair_scores.parquet",
                        columns=["pair_type", "stem_id_a", "stem_id_b", "relation", "either_high_alert",
                                 "p_main", "p_runner"])
    stems = pd.read_parquet(paths.PROCESSED / "stems.parquet", columns=["stem", "stem_display"])
    sprof = pd.read_parquet(paths.PROCESSED / "stem_profiles.parquet")
    gen = np.array([generic_named(s, i) for s, i in zip(stems.stem_display, sprof.primary_ingredients)])
    t = test_units(pd.read_csv(paths.GROUND_TRUTH / "indian_test_pairs.csv"))
    test_stems = set(t.stem_a) | set(t.stem_b)
    in_test = stems.stem.isin(test_stems).to_numpy()

    ia, ib = d.stem_id_a.to_numpy(), d.stem_id_b.to_numpy()
    rel = d.relation.astype(str).to_numpy()
    ok = ((d.pair_type.astype(str) != "extension").to_numpy() & (rel != "same_composition")
          & ~gen[ia] & ~gen[ib] & ~in_test[ia] & ~in_test[ib])
    p = d.p_main.to_numpy()
    danger = danger_levels(rel, d.either_high_alert.to_numpy(), cfg)
    critical = (p >= thr) & (danger >= 1.0)
    strata = [("critical", ok & critical, N_CRITICAL),
              ("high", ok & (p >= 0.9) & ~critical, N_HIGH),
              ("medium", ok & (p >= 0.5) & (p < 0.9) & ~critical, N_MEDIUM),
              ("low", ok & (p < 0.5), N_LOW)]
    used, rows = set(), []
    pool_sizes = {}
    for name, mask, n in strata:
        idx = np.flatnonzero(mask)
        pool_sizes[name] = len(idx)
        got = 0
        for i in rng.permutation(idx):
            if ia[i] in used or ib[i] in used:
                continue
            used.update((ia[i], ib[i]))
            rows.append((name, i))
            got += 1
            if got == n:
                break
    order = rng.permutation(len(rows))
    recs = []
    for k, j in enumerate(order, start=1):
        stratum, i = rows[j]
        a, b = (ia[i], ib[i]) if rng.random() < 0.5 else (ib[i], ia[i])
        recs.append({"pair_id": f"F{k:03d}", "brand_a": stems.stem_display.iloc[a].title(),
                     "brand_b": stems.stem_display.iloc[b].title(), "stratum": stratum,
                     "score_main": round(float(p[i]), 4), "score_runner_up": round(float(d.p_runner.iloc[i]), 4),
                     "danger": float(danger[i]), "relation": rel[i],
                     "composition_a": sprof.primary_ingredients.iloc[a], "composition_b": sprof.primary_ingredients.iloc[b],
                     "class_a": sprof.primary_class.iloc[a], "class_b": sprof.primary_class.iloc[b],
                     "high_alert_a": sprof.high_alert.iloc[a], "high_alert_b": sprof.high_alert.iloc[b],
                     "stem_a": stems.stem.iloc[a], "stem_b": stems.stem.iloc[b]})
    key = pd.DataFrame(recs)
    OUT.mkdir(parents=True, exist_ok=True)
    KEY_DIR.mkdir(parents=True, exist_ok=True)
    key[["pair_id", "brand_a", "brand_b"]].to_csv(OUT / "pharmacist_form_pairs.csv", index=False)
    key.to_csv(KEY_DIR / "pharmacist_form_key.csv", index=False)

    # rating sheet: one row per pair; each rater fills a copy
    wb = Workbook()
    ws = wb.active
    ws.title = "ratings"
    head = ["pair_id", "brand_a", "brand_b", "could_be_confused", "how_likely_1_to_5", "comment"]
    ws.append(head)
    for r in key[["pair_id", "brand_a", "brand_b"]].itertuples(index=False):
        ws.append(list(r) + ["", "", ""])
    yellow = PatternFill("solid", fgColor="FFF2CC")
    for j, w in enumerate([9, 22, 22, 18, 18, 40], start=1):
        ws.cell(row=1, column=j).font = Font(bold=True)
        ws.column_dimensions[ws.cell(row=1, column=j).column_letter].width = w
    for i in range(2, len(key) + 2):
        for j in (4, 5, 6):
            ws.cell(row=i, column=j).fill = yellow
            ws.cell(row=i, column=j).alignment = Alignment(wrap_text=True)
    dv1 = DataValidation(type="list", formula1='"' + ",".join(RATINGS) + '"', allow_blank=True)
    dv2 = DataValidation(type="list", formula1='"1,2,3,4,5"', allow_blank=True)
    ws.add_data_validation(dv1)
    ws.add_data_validation(dv2)
    dv1.add(f"D2:D{len(key) + 1}")
    dv2.add(f"E2:E{len(key) + 1}")
    ws.freeze_panes = "D2"
    info = wb.create_sheet("rater")
    for line in [["Rater ID (no name needed)", ""], ["Profession (e.g. hospital pharmacist)", ""],
                 ["Years of practice", ""], ["State / city", ""], ["Date", ""]]:
        info.append(line)
    info.column_dimensions["A"].width = 40
    info.column_dimensions["B"].width = 30
    wb.save(KEY_DIR / "pharmacist_rating_form.xlsx")

    counts = key.stratum.value_counts().reindex(["critical", "high", "medium", "low"])
    instr = f"""# Pharmacist rating form: instructions

**{len(key)} pairs of Indian medicine brand names** (`pharmacist_form_pairs.csv`; rating sheet
`data/validation/pharmacist_rating_form.xlsx`, one copy per rater). The pairs are shown in random order and
contain no compositions or scores, so raters judge the names only.

## Question for each pair

> *In everyday practice (a handwritten or printed prescription, or a name said aloud at the counter),
> could these two brand names be confused with each other?*

- **could_be_confused**: Yes / No / Unsure (required). This is used for agreement (Fleiss' kappa) and for the
  model's precision/recall/F1 against the majority vote.
- **how_likely_1_to_5**: 1 = very unlikely, 5 = very likely (optional, but helpful).
- **comment**: optional, e.g. "look-alike when handwritten", "sound-alike", "I know this mix-up".

Please rate independently, without searching for the products and without discussing with other raters.
Fill in the `rater` sheet: an ID only, no name needed. Expected time: about 20-30 minutes.

## For the team (do not send to raters)

- Strata (hidden key `data/validation/pharmacist_form_key.csv`, gitignored): {counts.to_dict()}.
  - critical: Critical tier (a high-alert drug, confusable at the audit threshold {thr:.3f});
  - high: score >= 0.9; medium: 0.5-0.9; low: < 0.5 (all among the blocking candidates, so even "low"
    pairs look somewhat alike).
- Pool sizes: {pool_sizes}.
- Pool rules: brand-name pairs with different stems and different compositions; no generic-chain or
  generic-named products; no stem of an Indian test brand; each brand appears at most once in the form.
- Generated by `scripts/phase6_form_pairs.py` (seed {SEED}). Re-running gives the same form.
- When ratings arrive, save each rater's sheet in `data/validation/ratings/` for the Phase 6 analysis.
- The rating study itself (recruiting pharmacists, consent, sending the form) is the team's task.
"""
    (OUT / "pharmacist_form_instructions.md").write_text(instr, encoding="utf-8")
    print(instr)
    print(key.groupby("stratum")[["score_main", "danger"]].describe().round(3).to_string())


if __name__ == "__main__":
    main()
