"""Phase 4, steps 8-10: market-wide audit (RQ1, RQ4) and the same-name table.

Input:  data/processed/pair_features.parquet (9.59M candidate pairs with features and composition labels)
        models/phase4_audit_scorers.json (+ model file), config/danger.json
        data/processed/stems.parquet, stem_profiles.parquet, unit_profiles.parquet, brands_clean.parquet
Output: data/processed/audit_pair_scores.parquet       every candidate pair: scores, danger, tiers (gitignored)
        results/rq1_*.csv, results/rq4_*.csv, results/figures/rq1_*.png, rq4_*.png
        results/audit_report.md

Scorer: the main audit scorer and the runner-up were chosen by the rule in
results/rq2_revision_plan.md (models/phase4_audit_scorers.json). Tier thresholds
come from config/danger.json, fixed before this script was run.

Decision support and research only, not medical advice.

Run:  python scripts/phase4_audit.py
"""
from __future__ import annotations

import gc
import json
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from dawasafe.data.normalize import key_alnum  # noqa: E402
from dawasafe.features.pairwise import FEATURES  # noqa: E402
from dawasafe.models.baselines import BASELINES  # noqa: E402
from dawasafe.risk.danger import TIERS, danger_levels, load_config, tiers  # noqa: E402
from dawasafe.utils import paths  # noqa: E402

BATCH = 500_000
TOP_N = 25
MODELS = paths.ROOT / "models"
FIG = paths.RESULTS / "figures"
DISCLAIMER = ("**Decision support and research only, not medical advice.** A listed pair means the two names "
              "may be confused; it is not a judgement on either product. Patients should not switch, stop or "
              "substitute any medicine on the basis of this report; confirm with your doctor or pharmacist.")


def make_scorer(entry: dict):
    """Function: feature batch -> calibrated confusability in [0, 1]."""
    if entry["type"] == "model":
        model = joblib.load(MODELS / entry["file"])
        return lambda f: model.predict_proba(f[entry["features"]])[:, 1].astype(np.float32)
    fn, a, b = BASELINES[entry["baseline"]], entry["calibration_coef"], entry["calibration_intercept"]
    return lambda f: (1.0 / (1.0 + np.exp(-(a * fn(f).to_numpy() + b)))).astype(np.float32)


def mode_by(df: pd.DataFrame, keys: list[str], col: str) -> pd.Series:
    """Most frequent value of ``col`` per group (ties alphabetical)."""
    c = df.groupby(keys + [col], observed=True).size().rename("n").reset_index()
    c = c.sort_values(keys + ["n", col], ascending=[True] * len(keys) + [False, True])
    return c.drop_duplicates(keys).set_index(keys)[col]


def main() -> None:
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)  # noqa: E731
    cfg = load_config()
    sc = json.loads((MODELS / "phase4_audit_scorers.json").read_text(encoding="utf-8"))
    main_s, run_s = make_scorer(sc["main"]), make_scorer(sc["runner_up"])
    thr_main, thr_run = sc["main"]["threshold"], sc["runner_up"]["threshold"]

    # ---------------------------------------------------------------- score every candidate pair
    cols = ["pair_type", "stem_id_a", "stem_id_b", "variant_a", "variant_b"] + FEATURES + \
           ["label_relation", "label_either_high_alert"]
    src = pq.ParquetFile(paths.PROCESSED / "pair_features.parquet")
    parts = []
    for batch in src.iter_batches(batch_size=BATCH, columns=cols):
        f = batch.to_pandas()
        parts.append(pd.DataFrame({
            "pair_type": f["pair_type"].astype(str).astype("category"),
            "stem_id_a": f["stem_id_a"].to_numpy(np.int32), "stem_id_b": f["stem_id_b"].to_numpy(np.int32),
            "variant_a": f["variant_a"].astype(str), "variant_b": f["variant_b"].astype(str),
            "relation": f["label_relation"].astype(str), "either_high_alert": f["label_either_high_alert"].to_numpy(np.uint8),
            "p_main": main_s(f), "p_runner": run_s(f)}))
        for c in ("variant_a", "variant_b", "relation"):
            parts[-1][c] = parts[-1][c].astype("category")
        del f, batch
        gc.collect()
        log(f"scored {sum(len(p) for p in parts):,} / {src.metadata.num_rows:,}")
    from pandas.api.types import union_categoricals
    d = pd.DataFrame({c: (union_categoricals([p[c] for p in parts]) if isinstance(parts[0][c].dtype, pd.CategoricalDtype)
                          else np.concatenate([p[c].to_numpy() for p in parts]))
                      for c in parts[0].columns})
    del parts
    gc.collect()

    rel = d["relation"].to_numpy(dtype=object)
    ha = d["either_high_alert"].to_numpy()
    d["danger"] = danger_levels(rel, ha, cfg)
    d["risk"] = (d["p_main"] * d["danger"]).astype(np.float32)
    d["tier"] = pd.Categorical(tiers(d["p_main"].to_numpy(), thr_main, d["danger"].to_numpy(), cfg), categories=TIERS)
    sens = {}
    for name, cu in cfg["class_unknown_sensitivity"].items():
        dd = danger_levels(rel, ha, cfg, class_unknown=cu)
        sens[name] = (dd, pd.Categorical(tiers(d["p_main"].to_numpy(), thr_main, dd, cfg), categories=TIERS))
    d["tier_runner_up"] = pd.Categorical(tiers(d["p_runner"].to_numpy(), thr_run, d["danger"].to_numpy(), cfg),
                                         categories=TIERS)
    d.to_parquet(paths.PROCESSED / "audit_pair_scores.parquet", index=False)
    # from here on, integer codes instead of strings (9.6M rows on a ~6 GB laptop)
    del rel
    sens = {k: (v[0], np.asarray(v[1].codes)) for k, v in sens.items()}
    gc.collect()
    rel_cats = list(d["relation"].cat.categories)
    rel_code = d["relation"].cat.codes.to_numpy()
    RC = {c: i for i, c in enumerate(rel_cats)}
    log("danger and tiers done")

    # ---------------------------------------------------------------- context: names, companies, classes
    stems = pd.read_parquet(paths.PROCESSED / "stems.parquet", columns=["stem", "stem_display"])
    sprof = pd.read_parquet(paths.PROCESSED / "stem_profiles.parquet")
    uprof = pd.read_parquet(paths.PROCESSED / "unit_profiles.parquet").set_index(["stem", "variant"])
    b = pd.read_parquet(paths.PROCESSED / "brands_clean.parquet",
                        columns=["name", "manufacturer", "is_discontinued", "stem", "variant", "base_ingredients",
                                 "is_junk", "is_exact_duplicate"])
    b = b[~b.is_junk & ~b.is_exact_duplicate]
    for c in ("stem", "variant", "base_ingredients", "manufacturer"):
        b[c] = b[c].astype(str)
    mf_codes = {m: i for i, m in enumerate(sorted(b["manufacturer"].unique()))}
    stem_mf = mode_by(b, ["stem"], "manufacturer").reindex(stems.stem).map(mf_codes).fillna(-1) \
        .to_numpy(np.int32)
    unit_mf = mode_by(b, ["stem", "variant"], "manufacturer").map(mf_codes)
    stem_arr = stems["stem"].to_numpy(dtype=object)
    classes = sorted(set(sprof["primary_class"].fillna("")) | set(uprof["primary_class"].fillna("")))
    classes = [c for c in classes if c != ""]
    class_names = np.array(["(unknown)"] + classes, dtype=object)          # code 0 = unknown
    ccode = {c: i + 1 for i, c in enumerate(classes)}
    cls = sprof["primary_class"].fillna("").map(lambda c: ccode.get(c, 0)).to_numpy(np.int16)

    ia, ib = d["stem_id_a"].to_numpy(), d["stem_id_b"].to_numpy()
    ext = (d["pair_type"] == "extension").to_numpy()
    cls_a, cls_b = cls[ia].copy(), cls[ib].copy()
    if ext.any():
        ka = pd.MultiIndex.from_arrays([stem_arr[ia[ext]], d.loc[ext, "variant_a"].astype(str).to_numpy()])
        kb = pd.MultiIndex.from_arrays([stem_arr[ib[ext]], d.loc[ext, "variant_b"].astype(str).to_numpy()])
        cls_a[ext] = uprof["primary_class"].reindex(ka).fillna("").map(lambda c: ccode.get(c, 0)).to_numpy()
        cls_b[ext] = uprof["primary_class"].reindex(kb).fillna("").map(lambda c: ccode.get(c, 0)).to_numpy()
        mfa = unit_mf.reindex(ka).fillna(-1).to_numpy()
        mfb = unit_mf.reindex(kb).fillna(-2).to_numpy()
    same_company = stem_mf[ia] == stem_mf[ib]
    if ext.any():
        same_company[ext] = mfa == mfb

    conf = (d["p_main"] >= thr_main).to_numpy()
    diffcomp = rel_code != RC["same_composition"]
    cd = conf & diffcomp
    n_all = len(d)
    # reporting only: how the counts depend on the cut-off (the declared threshold stays the main result)
    pm = d["p_main"].to_numpy()
    tcode = np.asarray(d["tier"].cat.codes)
    cut_rows = []
    for cut in (thr_main, 0.5, 0.7, 0.9):
        c = pm >= cut
        cut_rows.append({"cut-off": round(float(cut), 3), "confusable": int(c.sum()),
                         "confusable, different compositions": int((c & diffcomp).sum()),
                         "share of candidates": float(c.mean()),
                         "with high-alert danger": int((c & (d["danger"].to_numpy() >= 1.0)).sum())})
    cut_tab = pd.DataFrame(cut_rows)
    cut_tab.to_csv(paths.RESULTS / "rq1_cutoff_sensitivity.csv", index=False)

    # ---------------------------------------------------------------- RQ1 counts
    tier_counts = pd.DataFrame({
        "main (class unknown 0.7)": d["tier"].value_counts().reindex(TIERS),
        "class unknown as medium (0.4)": pd.Series(np.bincount(sens["medium"][1], minlength=4), index=TIERS),
        "class unknown as high (0.8)": pd.Series(np.bincount(sens["high"][1], minlength=4), index=TIERS),
        f"runner-up scorer ({sc['runner_up']['scorer']})": d["tier_runner_up"].value_counts().reindex(TIERS),
    }).fillna(0).astype(int)
    tier_counts.to_csv(paths.RESULTS / "rq1_tier_counts.csv")
    rel_tab = pd.DataFrame({"not confusable": np.bincount(rel_code[~conf], minlength=len(rel_cats)),
                            "confusable": np.bincount(rel_code[conf], minlength=len(rel_cats))},
                           index=pd.Index(rel_cats, name="relation"))
    rel_tab.to_csv(paths.RESULTS / "rq1_relation_counts.csv")

    # by therapeutic class (a pair counts once for each distinct class on its two sides)
    ca, cb = cls_a[cd].astype(np.int64), cls_b[cd].astype(np.int64)
    tier_code = np.asarray(d["tier"].cat.codes)
    tc_cd = tier_code[cd].astype(np.int64)
    nk = len(class_names)
    # each pair counts once per distinct class on its two sides
    cnt = np.bincount(ca * 4 + tc_cd, minlength=nk * 4) + \
        np.bincount((cb * 4 + tc_cd)[cb != ca], minlength=nk * 4)
    by_class = pd.DataFrame(cnt.reshape(nk, 4), index=pd.Index(class_names, name="class"), columns=TIERS)
    by_class["total"] = by_class.sum(axis=1)
    by_class = by_class[by_class.total > 0].sort_values("total", ascending=False)
    by_class.to_csv(paths.RESULTS / "rq1_by_therapeutic_class.csv")
    pk, pn = np.unique(np.minimum(ca, cb) * nk + np.maximum(ca, cb), return_counts=True)
    o = np.argsort(-pn)[:20]
    class_pairs = pd.DataFrame({"class pair": [f"{class_names[k // nk]} | {class_names[k % nk]}" for k in pk[o]],
                                "confusable pairs": pn[o]}).set_index("class pair")
    class_pairs.to_csv(paths.RESULTS / "rq1_top_class_pairs.csv")
    log("RQ1 tables done")

    # ---------------------------------------------------------------- RQ4 confusion types
    strength = rel_code == RC["same_ingredients_diff_dose"]
    types = {"brand extension (same stem, different variant)": ext,
             "different stems, same company": ~ext & same_company,
             "different stems, different companies": ~ext & ~same_company,
             "strength variant (same ingredients, different dose)": strength}
    trow = []
    for name, m in types.items():
        mm = m & conf
        rec = {"confusion type": name, "candidate pairs": int(m.sum()), "confusable": int(mm.sum())}
        for k, tname in enumerate(TIERS):
            rec[tname] = int((mm & (tier_code == k)).sum())
        rec["share Critical+High"] = (rec["Critical"] + rec["High"]) / max(rec["confusable"], 1)
        trow.append(rec)
    type_tab = pd.DataFrame(trow)
    type_tab.to_csv(paths.RESULTS / "rq4_confusion_types.csv", index=False)
    rk = d["risk"].to_numpy()[cd].astype(np.float64)
    n_side = np.bincount(ca, minlength=nk) + np.bincount(cb, minlength=nk)
    s_side = np.bincount(ca, weights=rk, minlength=nk) + np.bincount(cb, weights=rk, minlength=nk)
    risk_by_class = pd.DataFrame({"count": n_side, "mean": np.divide(s_side, np.maximum(n_side, 1))},
                                 index=pd.Index(class_names, name="class")).query("count >= 500") \
        .sort_values("mean", ascending=False)
    risk_by_class.to_csv(paths.RESULTS / "rq4_risk_by_class.csv")
    ha_items = pd.read_parquet(paths.PROCESSED / "stem_profiles.parquet", columns=["high_alert"])["high_alert"] \
        .fillna("").to_numpy(dtype=object)
    crit = tier_code == TIERS.index("Critical")
    hi_a, hi_b = ha_items[ia[crit]], ha_items[ib[crit]]
    crit_items = pd.Series(np.r_[hi_a, hi_b]).replace("", np.nan).dropna().value_counts() \
        .rename_axis("ISMP high-alert class/drug").to_frame("critical-pair sides")
    crit_items.to_csv(paths.RESULTS / "rq4_critical_high_alert_items.csv")
    ext_diff = ext & np.isin(rel_code, [RC[c] for c in ("diff_ingredients_same_class",
                                                         "diff_ingredients_class_unknown", "different_class")])
    log("RQ4 tables done")

    # ---------------------------------------------------------------- top 25 + sensitivity overlap
    def top_idx(risk, mask):
        idx = np.flatnonzero(mask)
        order = np.lexsort((-d["p_main"].to_numpy()[idx], -risk[idx]))
        return idx[order[:TOP_N]]

    risk_main = d["risk"].to_numpy()
    top = top_idx(risk_main, cd)
    overlaps = {}
    for name in ("medium", "high"):
        r2 = d["p_main"].to_numpy() * sens[name][0]
        t2 = top_idx(r2, cd)
        overlaps[f"class unknown as {name}"] = len(set(top) & set(t2))
    r_run = d["p_runner"].to_numpy() * d["danger"].to_numpy()
    t_run = top_idx(r_run, (d["p_runner"].to_numpy() >= thr_run) & diffcomp)
    overlaps[f"runner-up scorer ({sc['runner_up']['scorer']})"] = len(set(top) & set(t_run))

    def example(stem, variant, ingredients):
        g = b[(b.stem == stem) & ((b.variant == variant) if variant is not None else True)]
        g2 = g[g.base_ingredients == ingredients]
        g = g2 if len(g2) else g
        g = g.sort_values("is_discontinued")
        return (g["name"].iloc[0], g["manufacturer"].iloc[0]) if len(g) else ("", "")

    def describe(rows):
        out = []
        for i in rows:
            rec = {"rank": len(out) + 1}
            for side, sid, var in (("a", ia[i], d["variant_a"].iloc[i]), ("b", ib[i], d["variant_b"].iloc[i])):
                st = stem_arr[sid]
                if ext[i] and (st, str(var)) in uprof.index:
                    prof = uprof.loc[(st, str(var))]
                    v = str(var)
                else:
                    prof = sprof.iloc[sid]
                    v = None
                ex, mf = example(st, v, prof["primary_ingredients"])
                rec[f"brand_{side}"] = stems["stem_display"].iloc[sid] + (f" {var}" if ext[i] and var else "")
                rec[f"example_product_{side}"] = ex
                rec[f"manufacturer_{side}"] = mf
                rec[f"composition_{side}"] = prof["primary_ingredients"]
                rec[f"class_{side}"] = prof["primary_class"]
                rec[f"high_alert_{side}"] = prof["high_alert"]
            rec.update(pair_type=str(d["pair_type"].iloc[i]), relation=rel_cats[rel_code[i]], tier=TIERS[tier_code[i]],
                       confusability=round(float(d["p_main"].iloc[i]), 3), danger=float(d["danger"].iloc[i]),
                       risk=round(float(risk_main[i]), 3))
            out.append(rec)
        return pd.DataFrame(out)

    top_tab = describe(top)
    top_tab.to_csv(paths.RESULTS / "rq4_top25_dangerous_pairs.csv", index=False)
    describe(t_run).to_csv(paths.RESULTS / "rq4_top25_runner_up.csv", index=False)
    log("top 25 done")

    # ---------------------------------------------------------------- same-name table (step 10)
    bb = b.copy()
    bb["key"] = bb["name"].map(key_alnum)
    g = bb.groupby("key")
    multi = g["base_ingredients"].nunique()
    multi = multi[multi > 1].index
    srows = []
    for k, grp in bb[bb.key.isin(multi)].groupby("key"):
        sets = {s: set(s.split(" + ")) for s in grp.base_ingredients.unique() if s}
        keys = list(sets)
        disjoint = any(not (sets[x] & sets[y]) for i, x in enumerate(keys) for y in keys[i + 1:])
        srows.append({"name_key": k, "example_name": grp["name"].iloc[0], "n_products": len(grp),
                      "compositions": " | ".join(keys), "manufacturers": " | ".join(sorted(set(grp.manufacturer))),
                      "different_drugs": disjoint})
    same_prod = pd.DataFrame(srows).sort_values(["different_drugs", "n_products"], ascending=False)
    same_prod.to_csv(paths.RESULTS / "rq4_same_name_products.csv", index=False)
    # brand level: one stem+variant used by several companies for drugs with nothing in common
    um = bb.groupby(["stem", "variant", "manufacturer"])["base_ingredients"].agg(lambda s: s.value_counts().index[0])
    brows = []
    for (st, v), grp in um.groupby(level=[0, 1]):
        if len(grp) < 2:
            continue
        comps = grp.to_dict()
        items = list(comps.items())
        pairs = [(m1, c1, m2, c2) for i, ((_, _, m1), c1) in enumerate(items) for (_, _, m2), c2 in items[i + 1:]
                 if c1 and c2 and not (set(c1.split(" + ")) & set(c2.split(" + ")))]
        if pairs:
            brows.append({"stem": st, "variant": v, "n_companies": len(grp),
                          "compositions_by_company": " | ".join(f"{m}: {c}" for (_, _, m), c in items)})
    same_brand = pd.DataFrame(brows).sort_values("n_companies", ascending=False)
    same_brand.to_csv(paths.RESULTS / "rq4_same_name_brands.csv", index=False)
    lancet = {s: (bool((same_brand.stem == s).any()), int(bb.loc[bb.stem == s, "base_ingredients"].nunique()))
              for s in ("medzol", "flucor", "linamac")}
    log("same-name tables done")

    # ---------------------------------------------------------------- figures
    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 3))
    tc = tier_counts.iloc[:, 0].drop("Low")
    ax.bar(tc.index, tc.values, color=["0.15", "0.4", "0.65"])
    for i, v in enumerate(tc.values):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("confusable pairs")
    ax.set_title("Confusable brand pairs by risk tier (main audit)")
    plt.tight_layout()
    plt.savefig(FIG / "rq1_tier_counts.png", dpi=150)
    plt.close()
    top_cls = by_class.drop(index="(unknown)", errors="ignore").head(15)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    left = np.zeros(len(top_cls))
    for tname, colr in zip(["Critical", "High", "Moderate", "Low"], ["0.1", "0.35", "0.6", "0.85"]):
        ax.barh(top_cls.index, top_cls[tname], left=left, color=colr, label=tname, edgecolor="white", lw=0.3)
        left += top_cls[tname].to_numpy()
    ax.legend(fontsize=8)
    ax.set_xlabel("confusable pairs with different compositions (a pair counts for each class it touches)")
    ax.set_title("Therapeutic classes most involved")
    plt.tight_layout()
    plt.savefig(FIG / "rq1_by_class.png", dpi=150)
    plt.close()

    # ---------------------------------------------------------------- report
    n_conf, n_cd = int(conf.sum()), int(cd.sum())
    lines = [
        "# DawaSafe market audit (Phase 4: RQ1, RQ4)", "", DISCLAIMER, "",
        "Generated by `scripts/phase4_audit.py`.", "",
        "## How the confusability score was chosen", "",
        f"- Scorer: **{sc['main']['run']}: {sc['main']['scorer']}**, chosen by the rule fixed in "
        "`results/rq2_revision_plan.md` before experiments A and B were run: the highest pooled "
        f"leave-one-source-out MRR on the 161 Indian pairs ({sc['main']['loso_MRR']:.3f}) among the six baselines "
        "and the full-feature leave-one-source-out models. It was retrained on all ISMP data plus all 161 Indian "
        f"pairs ({sc['training_pairs']:,} training pairs, {sc['positives']} positives); the leave-one-source-out "
        "result is its performance estimate.",
        f"- Confusable = score ≥ {thr_main:.3f} (out-of-fold max-F1 threshold on that training set).",
        f"- Runner-up for the sensitivity check: {sc['runner_up']['run']}: {sc['runner_up']['scorer']} "
        f"(logistic calibration on the same training pairs; threshold {thr_run:.3f}).",
        "- Danger weights and tiers: `config/danger.json`, fixed before this run.",
        "- The score is a ranking signal trained on few positives; the threshold is set for the training "
        "class balance, so absolute counts depend on it and are best read together with the sensitivity rows "
        "and the tiers.", "",
        "## RQ1: scale", "",
        f"- Candidate pairs scored (blocking, Phase 2): **{n_all:,}** (blocking recall on the Indian ground truth "
        "84.1%, a coverage limitation).",
        f"- Confusable pairs: **{n_conf:,}**; with different compositions: **{n_cd:,}**.",
        f"- Brand extensions (same stem, different variant) containing different drugs: **{int(ext_diff.sum()):,}** "
        f"extension pairs, of which {int((ext_diff & conf).sum()):,} are scored confusable "
        "(relevant to CDSCO's 2026 consultation; the 30-sample audit in `results/phase2_extension_audit.md` "
        "confirmed 29/30 sampled stems).", "",
        "### Dependence on the cut-off (reporting only; the declared threshold is the main result)", "",
        "The threshold is the max-F1 point for the training class balance (about 1 positive per 3 "
        "negatives), far richer in positives than the market, so it flags a large share of the blocking "
        "candidates (which are already similar-looking names). Stricter cut-offs for reference:", "",
        cut_tab.round(3).to_markdown(index=False), "",
        "### Pairs by composition relation", "", rel_tab.to_markdown(), "",
        "### Risk tiers (confusable pairs; non-confusable pairs are Low)", "",
        tier_counts.to_markdown(), "",
        "Class-unknown sensitivity (team decision): the main setting gives these pairs danger 0.7 (High tier); "
        "as medium (0.4) they move to Moderate; as high (0.8) the tiers equal the main setting.", "",
        "### Therapeutic classes most involved (top 15; full table `results/rq1_by_therapeutic_class.csv`)", "",
        by_class.head(15).to_markdown(), "",
        "### Most frequent class pairs among confusable different-composition pairs", "",
        class_pairs.to_markdown(), "",
        "## RQ4: danger", "",
        "### Confusion types (overlapping rows)", "", type_tab.round(3).to_markdown(index=False), "",
        "### Classes with the highest mean risk (classes with ≥ 500 confusable pair-sides)", "",
        risk_by_class.head(15).round(3).to_markdown(), "",
        "### ISMP high-alert items behind Critical pairs", "", crit_items.head(15).to_markdown(), "",
        f"### Top {TOP_N} most dangerous pairs", "",
        "Ranked by risk = confusability × danger, then confusability. Brand = catalogue stem (+ variant for "
        "extension pairs); the example product and company are the most common live product with that "
        "composition.", "",
        top_tab[["rank", "brand_a", "composition_a", "brand_b", "composition_b", "relation", "tier",
                 "confusability", "risk"]].to_markdown(index=False), "",
        "### Sensitivity of the top-25 list", "",
        "\n".join(f"- {k}: {v}/{TOP_N} pairs shared with the main list" for k, v in overlaps.items()), "",
        "## Same-name table (step 10)", "",
        f"- Identical product names (normalised) with more than one drug set: {len(same_prod):,}; "
        f"with drug sets that share no ingredient: **{int(same_prod.different_drugs.sum()):,}** "
        "(`results/rq4_same_name_products.csv`).",
        f"- Brand names (stem + variant) used by several companies for drugs with nothing in common: "
        f"**{len(same_brand):,}** (`results/rq4_same_name_brands.csv`).",
        "- Lancet 2024 examples found in the brand-level table: "
        + ", ".join(f"{k} {'yes' if v[0] else 'no'} ({v[1]} drug set in A-Z)" for k, v in lancet.items())
        + ". Where A-Z lists only one drug for the name, the other product of the published same-name case "
          "is missing from the 2022 data, so no A-Z-based table can show it (a data limitation, not a "
          "matching failure).", "",
        "Name similarity cannot catch these; the app shows them as a separate same-name warning.", "",
        f"Runtime: {time.time() - t0:.0f} s.", ""]
    (paths.RESULTS / "audit_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
