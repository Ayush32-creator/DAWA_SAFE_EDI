"""Phase 4, steps 8-10: market-wide audit (RQ1, RQ4) and the same-name table.

Input:  data/processed/pair_features.parquet (9.59M candidate pairs with features and composition labels)
        models/phase4_audit_scorers.json (+ model file), config/danger.json
        data/processed/stems.parquet, stem_profiles.parquet, unit_profiles.parquet, brands_clean.parquet
        results/phase2_extension_audit.json
Output: data/processed/audit_pair_scores.parquet       every candidate pair: scores, danger, tiers (gitignored)
        results/rq1_*.csv, results/rq4_*.csv, results/figures/rq1_*.png
        results/audit_report.md

Scorer: the main audit scorer and the runner-up were chosen by the rule in
results/rq2_revision_plan.md (models/phase4_audit_scorers.json). Tier thresholds
come from config/danger.json, fixed before the audit was first run.

Presentation (team decisions, 2026-10-18): main tables cover brand-name pairs only;
pairs involving a generic-named product (generic chains such as DavaIndia, or plain
generic names; dawasafe.risk.audit_filters) are reported in a separate section.
The report leads with the tier counts and the strict-cut-off (0.9) count, shows how
the count depends on the threshold, and presents the top 25 as illustrative examples.

Decision support and research only, not medical advice.

Run:  python scripts/phase4_audit.py [--rescore | --relabel]
      (--rescore recomputes the 9.59M scores; otherwise the saved scores are reused.
       --relabel keeps the saved scores and refreshes the composition and high-alert
       labels from pair_features.parquet, e.g. after the data_issues 49/50 fix)
"""
from __future__ import annotations

import gc
import json
import sys
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from pandas.api.types import union_categoricals  # noqa: E402

from dawasafe.data.normalize import key_alnum  # noqa: E402
from dawasafe.features.pairwise import FEATURES  # noqa: E402
from dawasafe.models.baselines import BASELINES  # noqa: E402
from dawasafe.risk.audit_filters import generic_named  # noqa: E402
from dawasafe.risk.danger import TIERS, danger_levels, load_config, tiers  # noqa: E402
from dawasafe.utils import paths  # noqa: E402

BATCH = 500_000
TOP_N = 25
STRICT = 0.9
MODELS = paths.ROOT / "models"
FIG = paths.RESULTS / "figures"
SCORES = paths.PROCESSED / "audit_pair_scores.parquet"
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


def score_pairs(sc: dict, log) -> pd.DataFrame:
    """Main and runner-up confusability for every candidate pair (batched)."""
    main_s, run_s = make_scorer(sc["main"]), make_scorer(sc["runner_up"])
    cols = ["pair_type", "stem_id_a", "stem_id_b", "variant_a", "variant_b"] + FEATURES + \
           ["label_relation", "label_either_high_alert"]
    src = pq.ParquetFile(paths.PROCESSED / "pair_features.parquet")
    parts = []
    for batch in src.iter_batches(batch_size=BATCH, columns=cols):
        f = batch.to_pandas()
        part = pd.DataFrame({
            "pair_type": f["pair_type"].astype(str), "stem_id_a": f["stem_id_a"].to_numpy(np.int32),
            "stem_id_b": f["stem_id_b"].to_numpy(np.int32), "variant_a": f["variant_a"].astype(str),
            "variant_b": f["variant_b"].astype(str), "relation": f["label_relation"].astype(str),
            "either_high_alert": f["label_either_high_alert"].to_numpy(np.uint8),
            "p_main": main_s(f), "p_runner": run_s(f)})
        for c in ("pair_type", "variant_a", "variant_b", "relation"):
            part[c] = part[c].astype("category")
        parts.append(part)
        del f, batch
        gc.collect()
        log(f"scored {sum(len(p) for p in parts):,} / {src.metadata.num_rows:,}")
    d = pd.DataFrame({c: (union_categoricals([p[c] for p in parts]) if isinstance(parts[0][c].dtype, pd.CategoricalDtype)
                          else np.concatenate([p[c].to_numpy() for p in parts])) for c in parts[0].columns})
    d[["pair_type", "stem_id_a", "stem_id_b", "variant_a", "variant_b", "relation", "either_high_alert",
       "p_main", "p_runner"]].to_parquet(SCORES, index=False)
    return d


def relabel_scores(log) -> pd.DataFrame:
    """Saved scores with relation and either_high_alert re-read from pair_features.parquet.

    Rows are in the same order in both files (both follow candidate_pairs.parquet);
    the pair ids are checked before the labels are replaced. Scores are not touched.
    """
    d = pd.read_parquet(SCORES, columns=["pair_type", "stem_id_a", "stem_id_b", "variant_a", "variant_b",
                                         "relation", "either_high_alert", "p_main", "p_runner"])
    # only the saved scores are kept: derived columns (danger, risk, tier) from older runs would go stale
    # once the labels change (data_issues row 53)
    ids = ["pair_type", "stem_id_a", "stem_id_b", "variant_a", "variant_b"]
    rel, ha, i = [], [], 0
    src = pq.ParquetFile(paths.PROCESSED / "pair_features.parquet")
    for batch in src.iter_batches(batch_size=BATCH, columns=ids + ["label_relation", "label_either_high_alert"]):
        f = batch.to_pandas()
        n = len(f)
        for c in ids:
            if not (d[c].iloc[i:i + n].astype(str).to_numpy() == f[c].astype(str).to_numpy()).all():
                raise ValueError(f"pair order differs between saved scores and pair_features ({c})")
        rel.append(f["label_relation"].astype(str).astype("category"))
        ha.append(f["label_either_high_alert"].to_numpy(np.uint8))
        i += n
        del f, batch
    if i != len(d):
        raise ValueError("saved scores and pair_features have different lengths")
    d["relation"] = pd.Categorical(union_categoricals(rel))
    d["either_high_alert"] = np.concatenate(ha)
    del rel, ha
    gc.collect()
    d.to_parquet(SCORES, index=False)
    log(f"relabelled {len(d):,} saved pairs (scores unchanged)")
    return d


def main(rescore: bool = False, relabel: bool = False) -> None:
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)  # noqa: E731
    cfg = load_config()
    sc = json.loads((MODELS / "phase4_audit_scorers.json").read_text(encoding="utf-8"))
    thr_main, thr_run = sc["main"]["threshold"], sc["runner_up"]["threshold"]
    if rescore or not SCORES.exists():
        d = score_pairs(sc, log)
    else:
        d = relabel_scores(log) if relabel else pd.read_parquet(SCORES)
        for c in ("pair_type", "variant_a", "variant_b", "relation"):
            d[c] = d[c].astype("category")
        log(f"loaded saved scores for {len(d):,} pairs (use --rescore to recompute)")

    # ---------------------------------------------------------------- danger and tiers (integer codes: ~6 GB laptop)
    rel_cats = list(d["relation"].cat.categories)
    rel_code = np.asarray(d["relation"].cat.codes)
    RC = {c: i for i, c in enumerate(rel_cats)}
    ha = d["either_high_alert"].to_numpy()
    rel_obj = np.asarray(rel_cats, dtype=object)[rel_code]
    p_main, p_run = d["p_main"].to_numpy(), d["p_runner"].to_numpy()
    danger = danger_levels(rel_obj, ha, cfg)
    sens_danger = {k: danger_levels(rel_obj, ha, cfg, class_unknown=v) for k, v in cfg["class_unknown_sensitivity"].items()}
    del rel_obj
    gc.collect()
    tcode = {n: np.asarray(pd.Categorical(t, categories=TIERS).codes, dtype=np.int8) for n, t in {
        "main": tiers(p_main, thr_main, danger, cfg),
        "medium": tiers(p_main, thr_main, sens_danger["medium"], cfg),
        "high": tiers(p_main, thr_main, sens_danger["high"], cfg),
        "runner": tiers(p_run, thr_run, danger, cfg),
        "strict": tiers(p_main, STRICT, danger, cfg)}.items()}
    risk = (p_main * danger).astype(np.float32)
    log("danger and tiers done")

    # ---------------------------------------------------------------- context: names, companies, classes, generic names
    stems = pd.read_parquet(paths.PROCESSED / "stems.parquet", columns=["stem", "stem_display"])
    sprof = pd.read_parquet(paths.PROCESSED / "stem_profiles.parquet")
    uprof = pd.read_parquet(paths.PROCESSED / "unit_profiles.parquet").set_index(["stem", "variant"])
    b = pd.read_parquet(paths.PROCESSED / "brands_clean.parquet",
                        columns=["name", "manufacturer", "is_discontinued", "stem", "variant", "base_ingredients",
                                 "is_junk", "is_exact_duplicate"])
    b = b[~b.is_junk & ~b.is_exact_duplicate]
    for c in ("stem", "variant", "base_ingredients", "manufacturer"):
        b[c] = b[c].astype(str)
    gen = np.array([generic_named(s, i) for s, i in zip(stems.stem_display, sprof.primary_ingredients)])
    mf_codes = {m: i for i, m in enumerate(sorted(b["manufacturer"].unique()))}
    stem_mf = mode_by(b, ["stem"], "manufacturer").reindex(stems.stem).map(mf_codes).fillna(-1).to_numpy(np.int32)
    unit_mf = mode_by(b, ["stem", "variant"], "manufacturer").map(mf_codes)
    stem_arr = stems["stem"].to_numpy(dtype=object)
    classes = [c for c in sorted(set(sprof["primary_class"].fillna("")) | set(uprof["primary_class"].fillna(""))) if c]
    class_names = np.array(["(unknown)"] + classes, dtype=object)          # code 0 = unknown
    ccode = {c: i + 1 for i, c in enumerate(classes)}
    cls = sprof["primary_class"].fillna("").map(lambda c: ccode.get(c, 0)).to_numpy(np.int16)
    ha_items = sprof["high_alert"].fillna("").to_numpy(dtype=object)

    ia, ib = d["stem_id_a"].to_numpy(), d["stem_id_b"].to_numpy()
    ext = (d["pair_type"] == "extension").to_numpy()
    cls_a, cls_b = cls[ia].copy(), cls[ib].copy()
    same_company = stem_mf[ia] == stem_mf[ib]
    if ext.any():
        ka = pd.MultiIndex.from_arrays([stem_arr[ia[ext]], d.loc[ext, "variant_a"].astype(str).to_numpy()])
        kb = pd.MultiIndex.from_arrays([stem_arr[ib[ext]], d.loc[ext, "variant_b"].astype(str).to_numpy()])
        cls_a[ext] = uprof["primary_class"].reindex(ka).fillna("").map(lambda c: ccode.get(c, 0)).to_numpy()
        cls_b[ext] = uprof["primary_class"].reindex(kb).fillna("").map(lambda c: ccode.get(c, 0)).to_numpy()
        same_company[ext] = unit_mf.reindex(ka).fillna(-1).to_numpy() == unit_mf.reindex(kb).fillna(-2).to_numpy()
    generic_pair = gen[ia] | gen[ib]
    diffcomp = rel_code != RC["same_composition"]
    nk = len(class_names)

    # ---------------------------------------------------------------- tables for a subset of pairs
    def section(sel: np.ndarray) -> dict:
        conf = sel & (p_main >= thr_main)
        cd = conf & diffcomp
        out = {"n": int(sel.sum()), "confusable": int(conf.sum()), "confusable_diff": int(cd.sum())}
        tc = {}
        for name, label in (("main", "main (class unknown 0.7)"), ("medium", "class unknown as medium (0.4)"),
                            ("high", "class unknown as high (0.8)"),
                            ("runner", f"runner-up scorer ({sc['runner_up']['scorer']})"),
                            ("strict", f"strict cut-off {STRICT}")):
            tc[label] = np.bincount(tcode[name][sel], minlength=4)
        out["tier_counts"] = pd.DataFrame(tc, index=TIERS)
        cut_rows = []
        for cut in (thr_main, 0.5, 0.7, STRICT):
            c = sel & (p_main >= cut)
            cut_rows.append({"cut-off": round(float(cut), 3), "confusable": int(c.sum()),
                             "confusable, different compositions": int((c & diffcomp).sum()),
                             "share of pairs": float(c.sum() / max(sel.sum(), 1)),
                             "with high-alert danger": int((c & (danger >= 1.0)).sum())})
        out["cutoffs"] = pd.DataFrame(cut_rows)
        out["relations"] = pd.DataFrame(
            {"not confusable": np.bincount(rel_code[sel & ~conf], minlength=len(rel_cats)),
             "confusable": np.bincount(rel_code[conf], minlength=len(rel_cats))},
            index=pd.Index(rel_cats, name="relation"))
        ca, cb = cls_a[cd].astype(np.int64), cls_b[cd].astype(np.int64)
        tcd = tcode["main"][cd].astype(np.int64)
        cnt = np.bincount(ca * 4 + tcd, minlength=nk * 4) + np.bincount((cb * 4 + tcd)[cb != ca], minlength=nk * 4)
        bc = pd.DataFrame(cnt.reshape(nk, 4), index=pd.Index(class_names, name="class"), columns=TIERS)
        bc["total"] = bc.sum(axis=1)
        out["by_class"] = bc[bc.total > 0].sort_values("total", ascending=False)
        pk, pn = np.unique(np.minimum(ca, cb) * nk + np.maximum(ca, cb), return_counts=True)
        o = np.argsort(-pn)[:20]
        out["class_pairs"] = pd.DataFrame({"class pair": [f"{class_names[k // nk]} | {class_names[k % nk]}"
                                                         for k in pk[o]], "confusable pairs": pn[o]}).set_index("class pair")
        types = {"brand extension (same stem, different variant)": ext,
                 "different stems, same company": ~ext & same_company,
                 "different stems, different companies": ~ext & ~same_company,
                 "strength variant (same ingredients, different dose)": rel_code == RC["same_ingredients_diff_dose"]}
        trow = []
        for name, m in types.items():
            mm = m & conf
            rec = {"confusion type": name, "candidate pairs": int((m & sel).sum()), "confusable": int(mm.sum())}
            for k, tname in enumerate(TIERS):
                rec[tname] = int((mm & (tcode["main"] == k)).sum())
            rec["share Critical+High"] = (rec["Critical"] + rec["High"]) / max(rec["confusable"], 1)
            trow.append(rec)
        out["types"] = pd.DataFrame(trow)
        rk = risk[cd].astype(np.float64)
        n_side = np.bincount(ca, minlength=nk) + np.bincount(cb, minlength=nk)
        s_side = np.bincount(ca, weights=rk, minlength=nk) + np.bincount(cb, weights=rk, minlength=nk)
        out["risk_by_class"] = pd.DataFrame({"count": n_side, "mean risk": s_side / np.maximum(n_side, 1)},
                                            index=pd.Index(class_names, name="class")) \
            .query("count >= 500").sort_values("mean risk", ascending=False)
        crit = sel & (tcode["main"] == 0)
        # Critical = a high-alert drug and different compositions; split by ingredients vs dose only
        # (team request 2026-10-21; the danger rule itself is unchanged)
        dose = rel_code == RC["same_ingredients_diff_dose"]
        split = {}
        for name, label in (("main", "main (class unknown 0.7)"), ("strict", f"strict cut-off {STRICT}")):
            c = sel & (tcode[name] == 0)
            split[label] = [int((c & ~dose).sum()), int((c & dose).sum()), int(c.sum())]
        out["critical_split"] = pd.DataFrame(split, index=pd.Index(
            ["different ingredients (high-alert drug involved)", "same ingredients, different dose (high-alert drug)",
             "Critical total"], name="Critical pairs"))
        out["critical_items"] = pd.Series(np.r_[ha_items[ia[crit]], ha_items[ib[crit]]]).replace("", np.nan) \
            .dropna().value_counts().rename_axis("ISMP high-alert class/drug").to_frame("critical-pair sides")
        ext_diff = sel & ext & np.isin(rel_code, [RC[c] for c in ("diff_ingredients_same_class",
                                                                  "diff_ingredients_class_unknown", "different_class")])
        out["ext_diff"], out["ext_diff_conf"] = int(ext_diff.sum()), int((ext_diff & conf).sum())

        def top_idx(r, mask, p):
            idx = np.flatnonzero(mask)
            return idx[np.lexsort((-p[idx], -r[idx]))[:TOP_N]]

        out["top"] = top_idx(risk, cd, p_main)
        ov = {}
        for name in ("medium", "high"):
            ov[f"class unknown as {name}"] = len(set(out["top"]) & set(top_idx(p_main * sens_danger[name], cd, p_main)))
        out["top_runner"] = top_idx(p_run * danger, sel & (p_run >= thr_run) & diffcomp, p_run)
        ov[f"runner-up scorer ({sc['runner_up']['scorer']})"] = len(set(out["top"]) & set(out["top_runner"]))
        out["overlaps"] = ov
        # count vs threshold (curve)
        grid = np.round(np.arange(0.05, 1.0, 0.01), 2)
        pd_sorted = np.sort(p_main[sel & diffcomp])
        pc_sorted = np.sort(p_main[sel & diffcomp & (danger >= 1.0)])
        out["curve"] = pd.DataFrame({"threshold": grid,
                                     "confusable, different compositions": len(pd_sorted) - np.searchsorted(pd_sorted, grid),
                                     "of which high-alert (Critical)": len(pc_sorted) - np.searchsorted(pc_sorted, grid)})
        return out

    brand = ~generic_pair
    S = section(brand)
    G = section(generic_pair)
    log("tables done")

    def example(stem, variant, ingredients):
        g = b[(b.stem == stem) & ((b.variant == variant) if variant is not None else True)]
        g2 = g[g.base_ingredients == ingredients]
        g = (g2 if len(g2) else g).sort_values("is_discontinued")
        return (g["name"].iloc[0], g["manufacturer"].iloc[0]) if len(g) else ("", "")

    def describe(rows, p, r, tier_key):
        out = []
        for i in rows:
            rec = {"rank": len(out) + 1}
            for side, sid, var in (("a", ia[i], d["variant_a"].iloc[i]), ("b", ib[i], d["variant_b"].iloc[i])):
                st = stem_arr[sid]
                if ext[i] and (st, str(var)) in uprof.index:
                    prof, v = uprof.loc[(st, str(var))], str(var)
                else:
                    prof, v = sprof.iloc[sid], None
                ex, mf = example(st, v, prof["primary_ingredients"])
                rec[f"brand_{side}"] = stems["stem_display"].iloc[sid] + (f" {var}" if ext[i] and var else "")
                rec[f"example_product_{side}"] = ex
                rec[f"manufacturer_{side}"] = mf
                rec[f"composition_{side}"] = prof["primary_ingredients"]
                rec[f"class_{side}"] = prof["primary_class"]
                rec[f"high_alert_{side}"] = prof["high_alert"]
            rec.update(pair_type=str(d["pair_type"].iloc[i]), relation=rel_cats[rel_code[i]],
                       tier=TIERS[tcode[tier_key][i]], confusability=round(float(p[i]), 3),
                       danger=float(danger[i]), risk=round(float(r[i]), 3))
            out.append(rec)
        return pd.DataFrame(out)

    top_tab = describe(S["top"], p_main, risk, "main")
    top_tab.to_csv(paths.RESULTS / "rq4_top25_dangerous_pairs.csv", index=False)
    describe(S["top_runner"], p_run, p_run * danger, "runner").to_csv(paths.RESULTS / "rq4_top25_runner_up.csv",
                                                                      index=False)
    gen_top = describe(G["top"][:10], p_main, risk, "main")
    gen_top.to_csv(paths.RESULTS / "rq4_top10_generic_named.csv", index=False)
    S["tier_counts"].to_csv(paths.RESULTS / "rq1_tier_counts.csv")
    S["cutoffs"].to_csv(paths.RESULTS / "rq1_cutoff_sensitivity.csv", index=False)
    S["curve"].to_csv(paths.RESULTS / "rq1_threshold_curve.csv", index=False)
    S["relations"].to_csv(paths.RESULTS / "rq1_relation_counts.csv")
    S["by_class"].to_csv(paths.RESULTS / "rq1_by_therapeutic_class.csv")
    S["class_pairs"].to_csv(paths.RESULTS / "rq1_top_class_pairs.csv")
    S["types"].to_csv(paths.RESULTS / "rq4_confusion_types.csv", index=False)
    S["risk_by_class"].to_csv(paths.RESULTS / "rq4_risk_by_class.csv")
    S["critical_items"].to_csv(paths.RESULTS / "rq4_critical_high_alert_items.csv")
    pd.concat({"brand-name pairs": S["critical_split"], "generic-named pairs": G["critical_split"]},
              names=["subset"]).to_csv(paths.RESULTS / "rq4_critical_split.csv")
    G["tier_counts"].to_csv(paths.RESULTS / "rq1_generic_named_tier_counts.csv")
    log("top lists done")

    # ---------------------------------------------------------------- same-name table (step 10)
    bb = b.copy()
    bb["key"] = bb["name"].map(key_alnum)
    multi = bb.groupby("key")["base_ingredients"].nunique()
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
    um = bb.groupby(["stem", "variant", "manufacturer"])["base_ingredients"].agg(lambda s: s.value_counts().index[0])
    gen_stems = set(stem_arr[gen])
    brows = []
    for (st, v), grp in um.groupby(level=[0, 1]):
        if len(grp) < 2:
            continue
        items = list(grp.to_dict().items())
        clash = any(c1 and c2 and not (set(c1.split(" + ")) & set(c2.split(" + ")))
                    for i, (_, c1) in enumerate(items) for _, c2 in items[i + 1:])
        if clash:
            brows.append({"stem": st, "variant": v, "n_companies": len(grp), "generic_named": st in gen_stems,
                          "compositions_by_company": " | ".join(f"{m}: {c}" for (_, _, m), c in items)})
    same_brand = pd.DataFrame(brows).sort_values("n_companies", ascending=False)
    same_brand.to_csv(paths.RESULTS / "rq4_same_name_brands.csv", index=False)
    n_collide = len(same_brand)
    n_collide_brand = int((~same_brand.generic_named).sum())
    lancet = {s: (bool((same_brand.stem == s).any()), int(bb.loc[bb.stem == s, "base_ingredients"].nunique()))
              for s in ("medzol", "flucor", "linamac")}
    ext_audit = json.loads((paths.RESULTS / "phase2_extension_audit.json").read_text(encoding="utf-8"))
    log("same-name tables done")

    # ---------------------------------------------------------------- figures
    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    tc = S["tier_counts"][["main (class unknown 0.7)", f"strict cut-off {STRICT}"]].drop("Low")
    x = np.arange(len(tc))
    for j, (col, colr) in enumerate(zip(tc.columns, ["0.3", "0.7"])):
        ax.bar(x + (j - 0.5) * 0.38, tc[col], width=0.38, color=colr, label=col.replace("main", f"threshold {thr_main:.2f}"))
        for xi, v in zip(x, tc[col]):
            ax.text(xi + (j - 0.5) * 0.38, v, f"{v:,}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(tc.index)
    ax.set_ylabel("brand-name pairs")
    ax.legend(fontsize=8)
    ax.set_title("Confusable brand-name pairs by risk tier")
    plt.tight_layout()
    plt.savefig(FIG / "rq1_tier_counts.png", dpi=150)
    plt.close()
    cv = S["curve"]
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    ax.plot(cv.threshold, cv["confusable, different compositions"], color="black", lw=1.5,
            label="confusable, different compositions")
    ax.plot(cv.threshold, cv["of which high-alert (Critical)"], color="0.5", lw=1.5, ls="--",
            label="of which a high-alert drug (Critical)")
    for t, lab in ((thr_main, f"declared threshold {thr_main:.2f}"), (STRICT, f"strict {STRICT}")):
        ax.axvline(t, color="0.6", lw=0.8, ls=":")
        ax.text(t, cv["confusable, different compositions"].max(), lab, rotation=90, va="top", ha="right", fontsize=7)
    ax.set_yscale("log")
    ax.set_xlabel("confusability threshold")
    ax.set_ylabel("brand-name pairs (log scale)")
    ax.set_title("How the number of confusable pairs depends on the threshold")
    ax.legend(fontsize=8, loc="lower left")
    plt.tight_layout()
    plt.savefig(FIG / "rq1_threshold_curve.png", dpi=150)
    plt.close()
    top_cls = S["by_class"].drop(index="(unknown)", errors="ignore").head(15)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    left = np.zeros(len(top_cls))
    for tname, colr in zip(TIERS, ["0.1", "0.35", "0.6", "0.85"]):
        ax.barh(top_cls.index, top_cls[tname], left=left, color=colr, label=tname, edgecolor="white", lw=0.3)
        left += top_cls[tname].to_numpy()
    ax.legend(fontsize=8)
    ax.set_xlabel("confusable brand-name pairs with different compositions (counted per class touched)")
    ax.set_title("Therapeutic classes most involved")
    plt.tight_layout()
    plt.savefig(FIG / "rq1_by_class.png", dpi=150)
    plt.close()

    # ---------------------------------------------------------------- report
    tcm = S["tier_counts"]
    cs = S["critical_split"]
    runner_overlap = S["overlaps"][f"runner-up scorer ({sc['runner_up']['scorer']})"]
    strict_row = S["cutoffs"].iloc[-1]
    lines = [
        "# DawaSafe market audit (Phase 4: RQ1, RQ4)", "", DISCLAIMER, "",
        "Generated by `scripts/phase4_audit.py`. Main tables cover **brand-name pairs**; pairs involving "
        "generic-named products (generic chains, plain generic names) are reported separately at the end.", "",
        "## Key findings", "",
        f"1. **Risk tiers (brand-name pairs):** at the declared threshold ({thr_main:.2f}), "
        f"{tcm.iloc[0, 0]:,} Critical (a high-alert drug involved), {tcm.iloc[1, 0]:,} High and "
        f"{tcm.iloc[2, 0]:,} Moderate pairs. Of the Critical pairs, {cs.iloc[0, 0]:,} have different ingredients "
        f"and {cs.iloc[1, 0]:,} have the same ingredients at a different dose (a strength mix-up of a high-alert drug).",
        f"2. **Strict cut-off ({STRICT}):** {int(strict_row['confusable, different compositions']):,} brand-name pairs "
        f"are confusable and contain different drugs, {int(strict_row['with high-alert danger']):,} of them with a "
        "high-alert drug. Counts fall steeply as the threshold rises (figure `results/figures/rq1_threshold_curve.png`), "
        "so the strict count is the conservative headline and the tiers show where the danger lies.",
        f"3. **Brand extensions with different drugs:** {ext_audit['same_manufacturer_stems']:,} brand stems "
        f"(one manufacturer, strict count) sell different drugs under variants of the same brand name "
        f"(30-sample audit: {ext_audit['sample_confirmed']}/{ext_audit['sample_size']} confirmed; "
        "`results/phase2_extension_audit.md`). This is the practice CDSCO's 2026 stakeholder consultation on "
        "brand-name extensions addresses; here it is quantified across the market.",
        f"4. **Cross-company name collisions:** {n_collide:,} brand names (stem + variant) are used by different "
        f"companies for drugs that share no ingredient ({n_collide_brand:,} excluding generic-named products). "
        "Name similarity cannot catch these; they need a same-name lookup, also relevant to the CDSCO consultation.", "",
        "## How the confusability score was chosen", "",
        f"- Scorer: **{sc['main']['run']}: {sc['main']['scorer']}**, chosen by the rule fixed in "
        "`results/rq2_revision_plan.md` before experiments A and B were run: the highest pooled "
        f"leave-one-source-out MRR on the 161 Indian pairs ({sc['main']['loso_MRR']:.3f}). Retrained on all ISMP data "
        f"plus all 161 Indian pairs ({sc['training_pairs']:,} training pairs, {sc['positives']} positives).",
        f"- Declared threshold {thr_main:.3f}: out-of-fold max-F1 on that training set (about 1 positive per 3 "
        "negatives, far richer in positives than the market), so it flags a large share of the blocking candidates.",
        f"- Runner-up for sensitivity checks: {sc['runner_up']['run']}: {sc['runner_up']['scorer']} "
        f"(logistic calibration; threshold {thr_run:.3f}).",
        "- Danger weights and tiers: `config/danger.json`, fixed before the audit was first run.",
        f"- Coverage: {len(d):,} candidate pairs from blocking (recall on the Indian ground truth 84.1%).", "",
        "## RQ1: scale (brand-name pairs)", "",
        f"Brand-name pairs among the candidates: {S['n']:,} (pairs with a generic-named product: {G['n']:,}).", "",
        "### Risk tiers", "",
        "Columns: the main audit; the two class-unknown settings (team decision: main 0.7 = High, medium 0.4 = "
        "Moderate, high 0.8 = same as main); the runner-up scorer; the strict cut-off.", "",
        tcm.to_markdown(), "",
        "### Dependence on the threshold", "",
        S["cutoffs"].round(3).to_markdown(index=False), "",
        "![threshold curve](figures/rq1_threshold_curve.png)", "",
        "### Pairs by composition relation", "", S["relations"].to_markdown(), "",
        "### Therapeutic classes most involved (top 15)", "", S["by_class"].head(15).to_markdown(), "",
        "### Most frequent class pairs among confusable different-composition pairs", "",
        S["class_pairs"].to_markdown(), "",
        f"Brand extensions (same stem, different variant) whose variants contain different drugs, as candidate "
        f"pairs: {S['ext_diff']:,} (all scored confusable: identical stems are maximally similar).", "",
        "## RQ4: danger (brand-name pairs)", "",
        "### Confusion types (overlapping rows)", "", S["types"].round(3).to_markdown(index=False), "",
        "### Classes with the highest mean risk (≥ 500 confusable pair-sides)", "",
        S["risk_by_class"].head(15).round(3).to_markdown(), "",
        "### Critical tier: different ingredients vs dose only", "",
        "Under `config/danger.json`, a pair is Critical when either side's composition is on the ISMP high-alert "
        "list and the two compositions differ. A different dose of the same ingredients counts as different "
        "(Medzol 1 mg vs Midzol 5/10 mg, both midazolam), because a strength mix-up of a high-alert drug can cause "
        "serious harm. Pairs with the identical composition are never Critical (danger 0.1, Low). The split below "
        "does not change the rule or the tier counts (`results/rq4_critical_split.csv`).", "",
        cs.to_markdown(), "",
        "### ISMP high-alert items behind Critical pairs", "", S["critical_items"].head(15).to_markdown(), "",
        f"### Illustrative examples: the {TOP_N} highest-risk brand-name pairs", "",
        "**These are examples, not a definitive ranking.** Many pairs score close to the maximum, so their order is "
        "unstable: the runner-up scorer shares "
        f"{runner_overlap}"
        f"/{TOP_N} of these pairs (class-unknown settings: "
        + ", ".join(f"{v}/{TOP_N}" for k, v in S["overlaps"].items() if k.startswith("class")) + ").", "",
        top_tab[["rank", "brand_a", "composition_a", "brand_b", "composition_b", "relation", "tier",
                 "confusability"]].to_markdown(index=False), "",
        "## Same-name table (step 10)", "",
        f"- Identical product names (normalised) with more than one drug set: {len(same_prod):,}; with drug sets that "
        f"share no ingredient: **{int(same_prod.different_drugs.sum()):,}** (`results/rq4_same_name_products.csv`).",
        f"- Brand names used by several companies for unrelated drugs: **{n_collide:,}** "
        f"({n_collide_brand:,} excluding generic-named stems; `results/rq4_same_name_brands.csv`).",
        "- Lancet 2024 examples: " + ", ".join(f"{k} {'found' if v[0] else 'not found'} ({v[1]} drug set in A-Z)"
                                              for k, v in lancet.items())
        + ". Where A-Z lists only one drug for the name, the other product of the published case is missing from "
          "the 2022 data (a data limitation, not a matching failure).", "",
        "## Generic-named products (separate section)", "",
        "Pairs where at least one side is a generic-named product: generic-chain products whose name is company + "
        "generic name (DavaIndia, Genericart, StayHappi, Danavish, ...) or plain generic names "
        "(`dawasafe.risk.audit_filters`). Their confusions are generic-name confusions (e.g. gliclazide vs "
        "glipizide combinations in the same chain), not brand-name confusion.", "",
        f"- Candidate pairs: {G['n']:,}; confusable with different compositions: {G['confusable_diff']:,}.", "",
        G["tier_counts"].to_markdown(), "",
        "Illustrative examples (10 highest risk):", "",
        gen_top[["rank", "brand_a", "composition_a", "brand_b", "composition_b", "tier", "confusability"]]
        .to_markdown(index=False), "",
        f"Runtime: {time.time() - t0:.0f} s.", ""]
    (paths.RESULTS / "audit_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main(rescore="--rescore" in sys.argv, relabel="--relabel" in sys.argv)
