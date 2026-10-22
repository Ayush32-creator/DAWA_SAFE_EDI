"""Phase 5c: precompute the lookup tables the prescription checker (and later the app) uses offline.

Output (data/processed/, gitignored):
  rx_alert_partners.parquet  per brand: confusable partners with score >= index_min_score (different
                             composition), top MAX_PARTNERS by risk, plus brand-extension partners
                             (other variants of the same stem with different drugs)
  rx_stem_info.parquet       per stem: display name, strengths, coarse forms, class, composition, use
  rx_unit_info.parquet       per brand unit (stem + variant): composition, class, main use, ISMP high-alert,
                             main manufacturer (most products; ties alphabetical, as in the audit)
                             category of the primary composition ('' if none; used to escalate brand-extension
                             notes, never shown) and number of catalogue products (Telma AM vs Telma H; brand-extension alerts list the most
                             common siblings first)
  rx_same_name.json          (stem, variant) units used by different companies for unrelated drugs
  rx_known_pairs.json        'known confusion' pairs at brand-unit level: stem -> [(own variant, partner
                             stem, partner variant, source id)], so that brand-extension pairs such as
                             Telma-AM / Telma-H (same stem) are kept; verified Indian
                             ground-truth pairs (both brands in A-Z; id = pair id) and ISMP pairs whose
                             both names are A-Z brand stems with different compositions (id = 'ISMP')

Settings: config/rx_alerts.json (index_min_score).

Run:  python scripts/phase5_build_alert_index.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from dawasafe.models.pairdata import unit_of
from dawasafe.risk.danger import TIERS, danger_levels, load_config, tiers
from dawasafe.rx.alerts import MAX_PARTNERS, coarse_form, norm_strength
from dawasafe.rx.alerts import load_config as load_rx_config
from dawasafe.utils import paths


def main() -> None:
    cfg = load_config()
    index_min = load_rx_config()["index_min_score"]
    sc = json.loads((paths.ROOT / "models" / "phase4_audit_scorers.json").read_text(encoding="utf-8"))
    d = pd.read_parquet(paths.PROCESSED / "audit_pair_scores.parquet",
                        columns=["pair_type", "stem_id_a", "stem_id_b", "variant_a", "variant_b", "relation",
                                 "either_high_alert", "p_main"])
    rel = d.relation.astype(str).to_numpy()
    ext = (d.pair_type.astype(str) == "extension").to_numpy()
    keep = (rel != "same_composition") & (ext | (d.p_main.to_numpy() >= index_min))
    d = d[keep].reset_index(drop=True)
    rel = d.relation.astype(str).to_numpy()
    danger = danger_levels(rel, d.either_high_alert.to_numpy(), cfg)
    d["tier"] = tiers(d.p_main.to_numpy(), sc["main"]["threshold"], danger, cfg)
    d["risk"] = d.p_main.to_numpy() * danger
    d["kind"] = np.where(d.pair_type.astype(str) == "extension", "brand extension", "similar name")

    stems = pd.read_parquet(paths.PROCESSED / "stems.parquet", columns=["stem", "stem_display"])
    sprof = pd.read_parquet(paths.PROCESSED / "stem_profiles.parquet")
    uprof = pd.read_parquet(paths.PROCESSED / "unit_profiles.parquet").set_index(["stem", "variant"])
    st, disp = stems.stem.to_numpy(dtype=object), stems.stem_display.to_numpy(dtype=object)

    def side(a, b, va, vb):
        cross = d.pair_type.astype(str).to_numpy() != "extension"
        out = pd.DataFrame({"stem": st[d[a]], "variant": np.where(cross, "", d[va].astype(str)),
                            "partner": st[d[b]], "partner_variant": np.where(cross, "", d[vb].astype(str)),
                            "confusability": d.p_main.to_numpy(), "risk": d.risk.to_numpy(), "tier": d.tier,
                            "kind": d.kind, "relation": rel})
        pid = d[b].to_numpy()
        out["partner_display"] = [disp[i].title() + (f" {v.upper()}" if v else "")
                                  for i, v in zip(pid, out.partner_variant)]
        comp = sprof.primary_ingredients.to_numpy(dtype=object)[pid]
        cls = sprof.primary_class.fillna("").to_numpy(dtype=object)[pid]
        e = ~cross
        if e.any():
            k = pd.MultiIndex.from_arrays([out.partner[e], out.partner_variant[e]])
            comp = comp.copy()
            cls = cls.copy()
            comp[e] = uprof.primary_ingredients.reindex(k).fillna("").to_numpy()
            cls[e] = uprof.primary_class.reindex(k).fillna("").to_numpy()
        out["partner_composition"], out["partner_class"] = comp, cls
        return out

    both = pd.concat([side("stem_id_a", "stem_id_b", "variant_a", "variant_b"),
                      side("stem_id_b", "stem_id_a", "variant_b", "variant_a")], ignore_index=True)
    both = both.sort_values(["stem", "variant", "risk", "confusability"], ascending=[True, True, False, False])
    both = both.groupby(["stem", "variant"], sort=False).head(MAX_PARTNERS).reset_index(drop=True)
    both.to_parquet(paths.PROCESSED / "rx_alert_partners.parquet", index=False)

    b = pd.read_parquet(paths.PROCESSED / "brands_clean.parquet",
                        columns=["stem", "variant", "strength", "form", "primary_use", "manufacturer", "is_junk",
                                 "is_exact_duplicate"])
    b = b[~b.is_junk & ~b.is_exact_duplicate]
    for c in ("variant", "strength", "form", "primary_use", "manufacturer"):
        b[c] = b[c].astype(object).where(b[c].notna(), "").astype(str)
    b = b.assign(stem=b.stem.astype(str), strength=b.strength.map(norm_strength),
                 form=b.form.map(coarse_form))
    agg = b.groupby("stem").agg(strengths=("strength", lambda s: "|".join(sorted(set(s) - {""}))),
                                forms=("form", lambda s: "|".join(sorted(set(s) - {""}))),
                                primary_use=("primary_use", lambda s: s[s != ""].mode().iloc[0] if (s != "").any() else ""))
    info = stems.merge(sprof[["stem", "primary_ingredients", "primary_class"]], on="stem").merge(
        agg, left_on="stem", right_index=True, how="left")
    info = pd.DataFrame({"stem": info.stem, "display": info.stem_display.str.title(),
                         "composition": info.primary_ingredients.fillna(""),
                         "therapeutic_class": info.primary_class.fillna(""),
                         "strengths": info.strengths.fillna(""), "forms": info.forms.fillna(""),
                         "primary_use": info.primary_use.fillna("")})
    info.to_parquet(paths.PROCESSED / "rx_stem_info.parquet", index=False)
    uagg = b.groupby(["stem", "variant"]).agg(
        n_products=("strength", "size"),
        primary_use=("primary_use", lambda s: s[s != ""].mode().iloc[0] if (s != "").any() else ""))
    units = pd.DataFrame({"stem": uprof.index.get_level_values(0).astype(str),
                          "variant": uprof.index.get_level_values(1).astype(str),
                          "composition": uprof.primary_ingredients.fillna("").to_numpy(),
                          "therapeutic_class": uprof.primary_class.fillna("").to_numpy(),
                          "high_alert": uprof.high_alert.fillna("").astype(str).to_numpy()})
    units = units.merge(uagg.reset_index(), on=["stem", "variant"], how="left")
    mf = b[b.manufacturer != ""].groupby(["stem", "variant", "manufacturer"]).size().rename("n").reset_index()
    mf = mf.sort_values(["stem", "variant", "n", "manufacturer"], ascending=[True, True, False, True])
    units = units.merge(mf.drop_duplicates(["stem", "variant"])[["stem", "variant", "manufacturer"]],
                        on=["stem", "variant"], how="left")
    units["manufacturer"] = units.manufacturer.fillna("")
    units["n_products"] = units.n_products.fillna(0).astype("int32")
    units["primary_use"] = units.primary_use.fillna("")
    units.to_parquet(paths.PROCESSED / "rx_unit_info.parquet", index=False)

    same = pd.read_csv(paths.RESULTS / "rq4_same_name_brands.csv", keep_default_na=False)
    (paths.PROCESSED / "rx_same_name.json").write_text(json.dumps(same[["stem", "variant"]].values.tolist()),
                                                       encoding="utf-8")
    t = pd.read_csv(paths.GROUND_TRUTH / "indian_test_pairs.csv")
    known = {}
    for r in t[t.use_kaggle_tasks.astype(bool)].itertuples(index=False):
        if not (isinstance(r.kaggle_name_a, str) and isinstance(r.kaggle_name_b, str)):
            continue
        (sa, va), (sb, vb) = unit_of(r.kaggle_name_a), unit_of(r.kaggle_name_b)
        known.setdefault(sa, []).append((va, sb, vb, r.pair_id))
        known.setdefault(sb, []).append((vb, sa, va, r.pair_id))
    n_gt = len(known)
    # ISMP pairs whose both names are A-Z brand stems, kept only if the Indian products differ in composition
    comp = info.set_index("stem").composition
    ismp = pd.read_csv(paths.GROUND_TRUTH / "ismp_confused_pairs.csv")
    n_ismp = 0
    for a, b in zip(ismp.name_a, ismp.name_b):
        if a == b or a not in comp.index or b not in comp.index or not comp[a] or comp[a] == comp[b]:
            continue
        n_ismp += 1
        if not any(e[1] == b for e in known.get(a, [])):
            known.setdefault(a, []).append(("", b, "", "ISMP"))
            known.setdefault(b, []).append(("", a, "", "ISMP"))
    (paths.PROCESSED / "rx_known_pairs.json").write_text(json.dumps(known), encoding="utf-8")

    per = both.groupby(["stem", "variant"]).size()
    print(f"partner rows {len(both):,} for {len(per):,} brand units "
          f"(median {per.median():.0f} partners); tiers: {both.tier.value_counts().reindex(TIERS).fillna(0).astype(int).to_dict()}")
    print(f"stem info {len(info):,}; same-name units {len(same):,}; known-pair stems {len(known)} "
          f"({n_gt} from the Indian ground truth; {n_ismp} ISMP pairs added)")


if __name__ == "__main__":
    main()
