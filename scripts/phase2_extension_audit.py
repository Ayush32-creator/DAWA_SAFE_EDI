"""Phase 2 check: 30-sample audit of brand-extension stems with different drug content.

The Phase 2 EDA counted stems "with >1 variant whose variants differ in drug
content" (29,998 at the time; 30,292 after the stem-audit parser fixes). That
rule is loose: it only asks for >1 variant and >1 base-drug set anywhere under
the stem. This script

1. draws 30 such stems at random (seed 42; the hand-checked draw is kept fixed) and writes each stem's products to
   results/phase2_extension_audit.csv, with the manual verdicts kept in
   VERDICTS below (checked by reading every product of the stem);
2. computes stricter counts over the whole population:
   - variant-level: at least two variants whose primary (most common)
     base-drug sets differ;
   - same manufacturer: the same, using only the stem's main manufacturer's
     products (a brand extension in the CDSCO sense).

Questions per sampled stem:
    parse_ok       stem/variant split is right for every product
    one_family     the variants come from one company (or one group)
    variants_differ  two variants really contain different drugs (not only a
                     difference inside one variant)
    verdict        confirmed = a brand extension containing a different drug

Run:  python scripts/phase2_extension_audit.py
"""
from __future__ import annotations

import json

import pandas as pd

from dawasafe.utils import paths

SEED, N = 42, 30

# stem -> (parse_ok, one_family, variants_differ, note). Checked by hand on 2026-10-18.
VERDICTS = {
    "levop": (True, False, True, "Levop (levofloxacin, 2 firms) vs Levop-A/-M (levocetirizine combos, Pax): "
                                 "cross-company"),
    "mitypod": (True, True, True, "CV adds clavulanic acid"),
    "acekay": (True, True, True, "MR/Plus add paracetamol"),
    "olkem": (True, True, True, "9 variants; A-Z lists 'Olkem H 40mg' as pantoprazole, probably a data error"),
    "cuflone": (True, True, True, "AM/M expectorant vs DX cold combination (A-Z truncates DX at 2 ingredients)"),
    "dyspas": (True, True, True, "drotaverine + mefenamic acid vs dicyclomine + nimesulide"),
    "vognac": (True, True, True, "D/DGM/SP: DGM is diacerein + glucosamine, no diclofenac"),
    "polarid": (True, True, True, "DXR adds domperidone, L adds levosulpiride"),
    "bronkion": (True, True, True, "three different combinations"),
    "rabinix": (True, False, True, "Forte-D-SR by another firm adds domperidone; parse 'forte d sr' correct"),
    "oflomik": (True, True, True, "OZ adds ornidazole"),
    "loxaquin": (True, True, True, "OZ adds ornidazole"),
    "rabtop": (True, True, True, "DSR domperidone vs LS levosulpiride"),
    "acuflu": (True, True, False, "the drug difference is inside the plain variant (tablet vs syrup); Plus "
                                  "matches the plain syrup; A-Z truncation: not a confirmed extension"),
    "moxinix": (True, True, True, "LP adds loteprednol (steroid)"),
    "momerex": (True, True, True, "F adds fusidic acid, S adds salicylic acid"),
    "livocet": (True, True, True, "AM adds ambroxol"),
    "xeroc": (True, True, True, "AX/D/LS three different combinations"),
    "umipep": (True, True, True, "D domperidone vs L levosulpiride"),
    "respifresh": (True, True, True, "A/D/LS/TR four different combinations"),
    "azilin": (True, True, True, "Plus adds cefixime; DS/XL same drug"),
    "xmet": (True, True, True, "G adds glimepiride, P adds pioglitazone; 'X Met P' joined to stem xmet "
                               "correctly"),
    "gudbie": (True, True, True, "DSR domperidone vs L levosulpiride"),
    "itzcare": (True, True, True, "itraconazole capsule vs Itzcare L = luliconazole cream: a different drug"),
    "tendonil": (True, True, True, "thiocolchicoside vs paracetamol partner"),
    "tarmis": (True, True, True, "A amlodipine, H hydrochlorothiazide"),
    "reclimet": (True, True, True, "PG replaces metformin with pioglitazone"),
    "qpano": (True, True, True, "D adds domperidone"),
    "vfex": (True, True, True, "M adds montelukast; Algen Remedies / Algen Healthcare are one group"),
    "cymex": (True, False, True, "TZ adds tinidazole (same firm as Cymex cipro); the plain name is also "
                                 "used by another firm for cyproheptadine (same-name case)"),
}


def _mode(s: pd.Series) -> str:
    return s.value_counts().sort_index().sort_values(ascending=False, kind="stable").index[0]


def main() -> None:
    b = pd.read_parquet(paths.PROCESSED / "brands_clean.parquet",
                        columns=["name", "manufacturer", "is_discontinued", "stem", "variant",
                                 "base_ingredients", "is_junk", "is_exact_duplicate"])
    b = b[~b.is_junk & ~b.is_exact_duplicate].copy()
    for c in ("stem", "variant", "base_ingredients", "manufacturer"):
        b[c] = b[c].astype(str)
    g = b.groupby("stem").agg(nv=("variant", "nunique"), nb=("base_ingredients", "nunique"))
    pop = g[(g.nv > 1) & (g.nb > 1)].index
    # The sample was drawn on 2026-10-18 (seed 42) and checked by hand; VERDICTS keeps it in draw
    # order. Later data fixes change the population (data_issues row 50 removed 4 stems), and a
    # fresh draw would replace the hand-checked stems, so the checked sample is kept while all of
    # its stems are still in the population.
    sample = list(VERDICTS) if set(VERDICTS) <= set(pop) else         pd.Index(pop).to_series().sample(N, random_state=SEED).tolist()

    # stricter counts over the whole population
    p = b[b.stem.isin(pop)]
    vprim = p.groupby(["stem", "variant"])["base_ingredients"].agg(_mode).reset_index()
    variant_level = vprim.groupby("stem")["base_ingredients"].nunique().gt(1)
    main_mf = p.groupby("stem")["manufacturer"].agg(_mode).rename("main_mf")
    pm = p.join(main_mf, on="stem")
    pm = pm[pm.manufacturer == pm.main_mf]
    vprim_m = pm.groupby(["stem", "variant"])["base_ingredients"].agg(_mode).reset_index()
    same_mf = vprim_m.groupby("stem").agg(nv=("variant", "nunique"), nb=("base_ingredients", "nunique"))
    same_mf = (same_mf.nv > 1) & (same_mf.nb > 1)

    rows = []
    for st in sample:
        x = b[b.stem == st]
        ok, fam, diff, note = VERDICTS.get(st, (None, None, None, "NOT CHECKED"))
        for r in x.groupby(["variant", "base_ingredients", "manufacturer"])["name"].agg(["size", "first"]) \
                .reset_index().to_dict("records"):
            rows.append({"stem": st, "variant": r["variant"], "base_ingredients": r["base_ingredients"],
                         "manufacturer": r["manufacturer"], "n_products": r["size"], "example": r["first"],
                         "parse_ok": ok, "one_family": fam, "variants_differ": diff,
                         "confirmed": bool(ok and diff), "note": note})
    out = pd.DataFrame(rows)
    out.to_csv(paths.RESULTS / "phase2_extension_audit.csv", index=False)

    per = out.drop_duplicates("stem")
    unchecked = [s for s in sample if s not in VERDICTS]
    n_conf = int(per.confirmed.sum())
    lines = ["# Phase 2 check: brand-extension stems with different drugs (30-sample audit)", "",
             "Generated by `scripts/phase2_extension_audit.py`; products of every sampled stem in "
             "`results/phase2_extension_audit.csv`.", "",
             "## Population", "",
             f"- Loose rule (Phase 2 EDA: >1 variant and >1 base-drug set under the stem): **{len(pop):,}** stems "
             "(29,998 in the original Phase 2 run; the stem-audit parser fixes changed it)",
             f"- Stricter, variant level (two variants whose main drug sets differ): **{int(variant_level.sum()):,}**",
             f"- Stricter, same manufacturer only (brand extension in the CDSCO sense): **{int(same_mf.sum()):,}**", "",
             f"## Sample of {N} stems (seed {SEED}), checked by hand", "",
             f"- Stem/variant parse correct: {int(per.parse_ok.sum())}/{N}",
             f"- Variants really contain different drugs: {int(per.variants_differ.sum())}/{N}",
             f"- One company or group: {int(per.one_family.sum())}/{N} "
             "(the others mix firms under one name: cross-company risk)",
             f"- **Confirmed brand extensions with a different drug: {n_conf}/{N}**", ""]
    if unchecked:
        lines += [f"**Not checked (sample changed): {', '.join(unchecked)}**", ""]
    lines += ["| stem | parse | one firm | variants differ | note |", "|---|---|---|---|---|"]
    lines += [f"| {r.stem} | {'yes' if r.parse_ok else 'no'} | {'yes' if r.one_family else 'no'} | "
              f"{'yes' if r.variants_differ else 'no'} | {r.note} |" for r in per.itertuples()]
    text = "\n".join(lines) + "\n"
    (paths.RESULTS / "phase2_extension_audit.md").write_text(text, encoding="utf-8")
    (paths.RESULTS / "phase2_extension_audit.json").write_text(json.dumps({
        "loose_rule_stems": int(len(pop)), "variant_level_stems": int(variant_level.sum()),
        "same_manufacturer_stems": int(same_mf.sum()), "sample_size": N,
        "sample_confirmed": n_conf, "sample_parse_ok": int(per.parse_ok.sum())}, indent=2), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
