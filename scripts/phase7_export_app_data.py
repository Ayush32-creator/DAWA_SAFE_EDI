"""Phase 7: export the small, derived files the Streamlit app reads (app/artifacts/).

The app never reads data/raw/ or the ISMP files. Everything here is derived from the
processed tables and the frozen Phase 4 audit scorer:

  rx_stem_info.parquet    per brand stem: display name, composition, class, strengths, forms, use
  stem_profiles.parquet   per brand stem: ingredients, doses, class, high-alert flag (danger in regulator mode)
  rx_unit_info.parquet    per brand unit (stem + variant): composition and class
  rx_alert_partners.parquet  precomputed partners per brand unit (copy of data/processed/)
  rx_same_name.json       brand units used by different companies for unrelated drugs
  rx_known_pairs.json     "known confusion" pairs (Indian ground truth; plus ISMP pairs unless --deploy)
  (the rx_* names match data/processed/, so dawasafe.rx.alerts.load_alert_index reads either folder)
  audit_pairs.parquet     dashboard table: brand-name pairs with different compositions at the strict
                          cut-off (score >= 0.9), as in the audit report's headline count
  audit_tables/*.csv      the brand-name audit tables from results/ (tiers, threshold curve, classes,
                          confusion types, top 25, same-name brands)
  scorer.joblib, scorer.json   frozen Phase 4 audit LightGBM and its threshold
  rx_alerts.json, danger.json  alert policy and danger config
  manifest.json           what was exported, sizes, the mode (local | deploy) and the counts the app
                          prints (products, brand stems): the app never hard-codes a data count

--deploy leaves out every ISMP-derived *list* (the ISMP known pairs), as required by the ISMP
licence for anything that leaves the team; per-pair tiers and high-alert flags are derived labels.

Run:  python scripts/phase7_export_app_data.py [--deploy]
"""
from __future__ import annotations

import json
import shutil
import sys

import numpy as np
import pandas as pd

from dawasafe.risk.audit_filters import generic_named
from dawasafe.risk.danger import danger_levels, load_config, tiers
from dawasafe.utils import paths

OUT = paths.ROOT / "app" / "artifacts"
STRICT = 0.9
AUDIT_TABLES = ["rq1_tier_counts.csv", "rq1_threshold_curve.csv", "rq1_by_therapeutic_class.csv",
                "rq1_relation_counts.csv", "rq1_top_class_pairs.csv", "rq4_confusion_types.csv",
                "rq4_risk_by_class.csv", "rq4_top25_dangerous_pairs.csv", "rq4_same_name_brands.csv",
                "rq1_generic_named_tier_counts.csv", "phase2_extension_audit.json"]


def main(deploy: bool = False) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "audit_tables").mkdir(exist_ok=True)

    info = pd.read_parquet(paths.PROCESSED / "rx_stem_info.parquet")
    info.to_parquet(OUT / "rx_stem_info.parquet", index=False)
    sprof = pd.read_parquet(paths.PROCESSED / "stem_profiles.parquet",
                            columns=["stem", "primary_ingredients", "primary_doses", "primary_class", "high_alert"])
    sprof.to_parquet(OUT / "stem_profiles.parquet", index=False)
    shutil.copy(paths.PROCESSED / "rx_alert_partners.parquet", OUT / "rx_alert_partners.parquet")
    shutil.copy(paths.PROCESSED / "rx_same_name.json", OUT / "rx_same_name.json")
    shutil.copy(paths.PROCESSED / "rx_unit_info.parquet", OUT / "rx_unit_info.parquet")

    known = json.loads((paths.PROCESSED / "rx_known_pairs.json").read_text(encoding="utf-8"))
    if deploy:
        known = {k: [e for e in v if e[3] != "ISMP"] for k, v in known.items()}
        known = {k: v for k, v in known.items() if v}
    (OUT / "rx_known_pairs.json").write_text(json.dumps(known), encoding="utf-8")

    # dashboard pair table: brand-name pairs, different composition, strict cut-off
    stems = pd.read_parquet(paths.PROCESSED / "stems.parquet", columns=["stem", "stem_display"])
    sp = pd.read_parquet(paths.PROCESSED / "stem_profiles.parquet", columns=["primary_ingredients", "primary_class"])
    gen = np.array([generic_named(s, i) for s, i in zip(stems.stem_display, sp.primary_ingredients.fillna(""))])
    # danger, risk and tier are recomputed here from the current labels with the audit's own functions
    # (data_issues row 53: the saved file can carry derived columns from an older audit run)
    d = pd.read_parquet(paths.PROCESSED / "audit_pair_scores.parquet",
                        columns=["pair_type", "stem_id_a", "stem_id_b", "variant_a", "variant_b", "relation",
                                 "either_high_alert", "p_main"])
    keep = ((d.p_main.to_numpy() >= STRICT) & (d.relation.astype(str).to_numpy() != "same_composition")
            & ~gen[d.stem_id_a.to_numpy()] & ~gen[d.stem_id_b.to_numpy()])
    d = d[keep].reset_index(drop=True)
    cfg = load_config()
    danger = danger_levels(d.relation.astype(str).to_numpy(dtype=object), d.either_high_alert.to_numpy(), cfg)
    d["risk"] = (d.p_main.to_numpy() * danger).astype(np.float32)
    d["tier"] = tiers(d.p_main.to_numpy(), STRICT, danger, cfg)
    disp = stems.stem_display.str.title().to_numpy(dtype=object)
    comp = sp.primary_ingredients.fillna("").to_numpy(dtype=object)
    cls = sp.primary_class.fillna("").to_numpy(dtype=object)

    def brand(ids, var):
        return [disp[i] + (f" {v.upper()}" if v else "") for i, v in zip(ids, var.astype(str))]

    ia, ib = d.stem_id_a.to_numpy(), d.stem_id_b.to_numpy()
    pairs = pd.DataFrame({
        "brand_a": brand(ia, d.variant_a), "brand_b": brand(ib, d.variant_b),
        "composition_a": comp[ia], "composition_b": comp[ib], "class_a": cls[ia], "class_b": cls[ib],
        "pair_type": np.where(d.pair_type.astype(str) == "extension", "brand extension", "different brands"),
        "relation": d.relation.astype(str), "high_alert": d.either_high_alert.astype(bool),
        "tier": d.tier.astype(str), "confusability": d.p_main.round(3), "risk": d.risk.round(3)})
    pairs = pairs.sort_values("risk", ascending=False).reset_index(drop=True)
    for c in ("class_a", "class_b", "pair_type", "relation", "tier"):
        pairs[c] = pairs[c].astype("category")
    pairs.to_parquet(OUT / "audit_pairs.parquet", index=False)

    for f in AUDIT_TABLES:
        shutil.copy(paths.RESULTS / f, OUT / "audit_tables" / f)
    shutil.copy(paths.ROOT / "models" / "phase4_audit_lgbm.joblib", OUT / "scorer.joblib")
    sc = json.loads((paths.ROOT / "models" / "phase4_audit_scorers.json").read_text(encoding="utf-8"))["main"]
    (OUT / "scorer.json").write_text(json.dumps({"features": sc["features"], "threshold": sc["threshold"],
                                                 "scorer": sc["scorer"], "run": sc["run"]}, indent=1),
                                     encoding="utf-8")
    shutil.copy(paths.ROOT / "config" / "rx_alerts.json", OUT / "rx_alerts.json")
    shutil.copy(paths.ROOT / "config" / "danger.json", OUT / "danger.json")

    files = {p.relative_to(OUT).as_posix(): p.stat().st_size for p in sorted(OUT.rglob("*")) if p.is_file()
             and p.name != "manifest.json"}
    manifest = {"mode": "deploy" if deploy else "local", "strict_cutoff": STRICT, "audit_pairs": len(pairs),
                "known_pair_stems": len(known),
                "products": len(pd.read_parquet(paths.PROCESSED / "brands_clean.parquet", columns=["stem"])),
                "brand_stems": len(stems),
                "ismp_known_pairs_included": not deploy, "files": files,
                "total_mb": round(sum(files.values()) / 1e6, 1)}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"mode {manifest['mode']}: {len(files)} files, {manifest['total_mb']} MB; audit pairs {len(pairs):,}; "
          f"known-pair stems {len(known)}")


if __name__ == "__main__":
    main("--deploy" in sys.argv)
