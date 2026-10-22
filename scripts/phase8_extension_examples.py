"""Phase 8: brand-extension escalations in the alert index (team review of the class rule).

For every brand-extension pair in the alert index (unordered; the plainer variant is shown as
"brand"), this applies the app's rules:
    dawasafe.rx.alerts.extension_escalation   note | escalated by high-alert | escalated by class
    dawasafe.rx.alerts.different_company      label "Similar name, different company" when the two
                                              units' main manufacturers differ (wording only)

Output: results/phase8/ext_class_rule_examples.csv     15 random class-rule escalations (seed 42)
        results/phase8/extension_escalation_counts.csv pairs by rule x label
Run:    python scripts/phase8_extension_examples.py   (needs data/processed/rx_*.parquet)
"""
from __future__ import annotations

import pandas as pd

from dawasafe.rx.alerts import different_company, extension_escalation
from dawasafe.utils import paths

SEED, N = 42, 15
OUT = paths.RESULTS / "phase8"


def main() -> None:
    p = pd.read_parquet(paths.PROCESSED / "rx_alert_partners.parquet")
    e = p[p.kind == "brand extension"].copy()
    disp = dict(zip(zip(e.partner, e.partner_variant), e.partner_display))
    u = pd.read_parquet(paths.PROCESSED / "rx_unit_info.parquet").set_index(["stem", "variant"])
    e["a"] = list(zip(e.stem, e.variant))
    e["b"] = list(zip(e.partner, e.partner_variant))
    e = e.assign(key=[tuple(sorted(k)) for k in zip(e.a, e.b)]).drop_duplicates("key")

    def info(k):
        r = u.loc[k]
        return {"class": r.therapeutic_class or "", "high_alert": r.high_alert or "", "manufacturer": r.manufacturer or ""}

    rows = []
    for a, b in zip(e.a, e.b):
        if (len(b[1]), b[1]) < (len(a[1]), a[1]):      # plainer variant first
            a, b = b, a
        ia, ib = info(a), info(b)
        why = extension_escalation(ia, ib)
        ca, cb = u.loc[a].composition, u.loc[b].composition
        added = sorted(set(cb.split(" + ")) - set(ca.split(" + ")))
        rows.append({"brand": disp.get(a, a[0]), "extension": disp.get(b, b[0]), "brand composition": ca,
                     "extension composition": cb, "added drug(s)": " + ".join(added) or "(none; different set)",
                     "brand class": ia["class"], "extension class": ib["class"],
                     "rule": "note" if not why else ("high-alert" if "high-alert" in why else "class"),
                     "label": "Similar name, different company" if different_company(ia, ib) else "Brand extension"})
    r = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    r[r.rule == "class"].sample(N, random_state=SEED).drop(columns=["rule", "label"]).to_csv(
        OUT / "ext_class_rule_examples.csv", index=False)
    counts = pd.crosstab(r.rule, r.label, margins=True, margins_name="total")
    counts.to_csv(OUT / "extension_escalation_counts.csv")
    print(counts.to_markdown())


if __name__ == "__main__":
    main()
