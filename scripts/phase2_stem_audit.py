"""Phase 2 check: 30-sample audit of product-name parsing (stem / variant / strength / form).

Draws 30 random usable products (seed 42) from brands_clean.parquet and writes
them with the current parse to results/phase2_stem_audit.csv. The manual
verdicts (checked by reading each name) are kept in VERDICTS below, so the
audit is reproducible and re-checkable after parser changes: if a sampled
name's parse no longer matches the verdict's expected values, the script says so.

Run:  python scripts/phase2_stem_audit.py
"""
from __future__ import annotations

import pandas as pd

from dawasafe.data.brand_parser import parse_name
from dawasafe.utils import paths

SEED, N = 42, 30

# name -> (expected stem, expected variant, expected strength, note).
# Checked by hand on 2026-10-16. Only names whose first parse was wrong carry a note.
VERDICTS = {
    "Tocef 500mg Capsule": ("tocef", "", "500mg", ""),
    "Licenil 5% Lotion": ("licenil", "", "5%", ""),
    "Roma-Q Tablet": ("roma", "q", "", ""),
    "Ondarom Syrup": ("ondarom", "", "", ""),
    "Forpan 40 Tablet": ("forpan", "", "40", ""),
    "Esosam L 75mg/40mg Capsule": ("esosam", "l", "75mg/40mg", "first parse: 'L' read as litres (strength); fixed"),
    "Meco-J 1500mcg Injection": ("meco", "j", "1500mcg", ""),
    "Feni 100mg Tablet": ("feni", "", "100mg", ""),
    "Clavtic 500mg Capsule": ("clavtic", "", "500mg", ""),
    "Met XL 3D 25/12.5": ("met", "xl 3d", "25/12.5", "first parse: '3D' read as strength; fixed"),
    "Itratuf SB Capsule": ("itratuf", "sb", "", ""),
    "Nimee 100mg Tablet": ("nimee", "", "100mg", ""),
    "Ofpil Kid 100mg Tablet DT": ("ofpil", "kid dt", "100mg", ""),
    "Deefix AZ Dry Syrup": ("deefix", "az", "", ""),
    "Clinsol Anti Acne Soap": ("clinsol", "", "",
                               "descriptive words ('anti acne') absorbed into the stem; known limitation, not fixed"),
    "Zerofen-SP Tablet": ("zerofen", "sp", "", ""),
    "Kuffcare-DX Syrup": ("kuffcare", "dx", "", ""),
    "Thrilpil Tablet": ("thrilpil", "", "", ""),
    "Dipcid-D Capsule": ("dipcid", "d", "", ""),
    "Laura-CL Tablet": ("laura", "cl", "", ""),
    "Mobikuff D Syrup": ("mobikuff", "d", "", ""),
    "Levomit 500mg Tablet": ("levomit", "", "500mg", ""),
    "Amiscape 10mg Tablet": ("amiscape", "", "10mg", ""),
    "Xappy-DR 80mg/250mg Tablet": ("xappy", "dr", "80mg/250mg", ""),
    "Gzlcon HT Cream": ("gzlcon", "ht", "", ""),
    "Lazart A 40mg/5mg Tablet": ("lazart", "a", "40mg/5mg", ""),
    "Gertac 150mg Tablet": ("gertac", "", "150mg", ""),
    "Esopav 40mg Tablet": ("esopav", "", "40mg", ""),
    "Cob-L 2500 Injection": ("cob", "l", "2500", "first parse: 'L' read as litres (strength); fixed"),
    "XTPara Drop": ("xtpara", "", "", ""),
}
FIRST_PARSE = {"stem_ok": 29, "all_ok": 26}   # result of the audit before the parser fixes


def main() -> None:
    b = pd.read_parquet(paths.PROCESSED / "brands_clean.parquet",
                        columns=["id", "name", "is_junk", "is_exact_duplicate"])
    b = b[~b["is_junk"] & ~b["is_exact_duplicate"]]
    sample = b.sample(N, random_state=SEED)
    rows = []
    for r in sample.itertuples(index=False):
        p = parse_name(r.name)
        exp = VERDICTS.get(r.name)
        rec = {"id": r.id, "name": r.name, "stem": p["stem"], "variant": p["variant"],
               "strength": p["strength"], "form": p["form"]}
        if exp is None:
            rec.update(expected_stem="", stem_ok=pd.NA, all_ok=pd.NA, note="not yet checked by hand")
        else:
            rec.update(expected_stem=exp[0], stem_ok=p["stem"] == exp[0],
                       all_ok=(p["stem"], p["variant"], p["strength"]) == exp[:3], note=exp[3])
        rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(paths.RESULTS / "phase2_stem_audit.csv", index=False)
    checked = df[df["stem_ok"].notna()]
    print(f"sample: {len(df)}, checked by hand: {len(checked)}")
    print(f"before fixes: stem correct {FIRST_PARSE['stem_ok']}/{N}, stem+variant+strength {FIRST_PARSE['all_ok']}/{N}")
    print(f"now:          stem correct {int(checked['stem_ok'].sum())}/{len(checked)}, "
          f"stem+variant+strength {int(checked['all_ok'].sum())}/{len(checked)}")
    print(df.loc[df["all_ok"] != True, ["name", "stem", "variant", "strength", "note"]].to_string(index=False))  # noqa: E712


if __name__ == "__main__":
    main()
