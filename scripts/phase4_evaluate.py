"""Phase 4, steps 4-7: evaluate on the Indian test set (RQ2, RQ3, transfer, SHAP).

Input:  data/ground_truth/indian_test_pairs.csv (161 pairs), models/phase4_*.joblib,
        data/processed/stems.parquet, brands_clean.parquet, phase4_train_pairs.parquet
Output: results/rq2_ranking.csv            ranking metrics per scorer and subset (main RQ2 table)
        results/rq2_classification.csv     ROC/PR-AUC vs hard and random negatives, P/R/F1
        results/rq2_paired_bootstrap.csv   per-pair paired bootstrap of MRR differences
        results/rq2_test_pair_scores.csv   scores and ranks of every test pair
        results/rq2_shap_importance.csv    global SHAP importance (training and test)
        results/rq2_test_pair_explanations.csv   top SHAP reasons per test pair
        results/rq2_report.md, results/figures/rq2_*.png

Subsets: all 161 pairs; without the 9 same-drug pairs (team decision); RQ3
subset = pairs where indian_normalize() changes at least one of the two stems.
Ranking metrics (MRR, Recall@K) are the main RQ2 results (team decision).
Bootstrap intervals resample test *pairs* (the two queries of a pair stay together).

Run:  python scripts/phase4_evaluate.py
"""
from __future__ import annotations

import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402

from dawasafe.features.pairwise import FEATURES  # noqa: E402
from dawasafe.models.baselines import BASELINES, baseline_scores  # noqa: E402
from dawasafe.models.evaluate import build_queries, ranks, test_units  # noqa: E402
from dawasafe.models.metrics import (K_VALUES, bootstrap_ci, classification_metrics,  # noqa: E402
                                     paired_bootstrap, ranking_metrics)
from dawasafe.models.pairdata import LENGTH_STYLE_FEATURES, unit_features, unordered_key  # noqa: E402
from dawasafe.pairs.query import CandidateIndex  # noqa: E402
from dawasafe.utils import paths  # noqa: E402

SEED = 42
RANDOM_NEG_PER_BRAND = 20
MODELS = paths.ROOT / "models"
FIG = paths.RESULTS / "figures"
MAIN = "LightGBM"


def score_all(f: pd.DataFrame, meta: dict) -> pd.DataFrame:
    """Baseline and model scores for a feature table."""
    s = baseline_scores(f)
    for name, file in meta["files"].items():
        m = joblib.load(MODELS / file)
        cols = meta["feature_sets"]["full" if "no Indian" not in name else "no_indian"]
        s[name] = m.predict_proba(f[cols])[:, 1]
    return s


def feature_group(f: str) -> str:
    base = f[4:] if f.startswith("ind_") else f
    if f.startswith("ind_"):
        return "C. Indian accent"
    if f == "hw":
        return "D. handwriting"
    if f in ("same_stem", "variant_differs", "suffix_extension"):
        return "variant"
    return "B. sound" if base.endswith(("_eq", "_sim")) else "A. spelling"


def main() -> None:
    meta = json.loads((MODELS / "phase4_models.json").read_text(encoding="utf-8"))
    scorers = list(BASELINES) + list(meta["files"])
    test = pd.read_csv(paths.GROUND_TRUTH / "indian_test_pairs.csv")
    t = test_units(test)
    stems = pd.read_parquet(paths.PROCESSED / "stems.parquet", columns=["stem"])["stem"].astype(str).tolist()
    b = pd.read_parquet(paths.PROCESSED / "brands_clean.parquet", columns=["stem", "variant", "is_junk"])
    units = b.loc[~b.is_junk, ["stem", "variant"]].astype(str).drop_duplicates()
    del b
    index = CandidateIndex(stems)

    # ---------------------------------------------------------------- ranking
    q = build_queries(t, stems, units, index)
    qf = unit_features(q.stem_q, q.variant_q, q.stem_c, q.variant_c)
    qs = score_all(qf, meta)
    r = ranks(pd.concat([q, qs], axis=1), scorers)
    flags = t.set_index("pair_id")[["same_drug_pair", "indian_norm_changes", "sheet"]]
    r = r.join(flags, on="pair_id")
    subsets = {"all pairs": r.index == r.index,
               "without same-drug pairs": ~r["same_drug_pair"].astype(bool),
               "RQ3 subset (Indian normalisation changes a name)": r["indian_norm_changes"].astype(bool)}
    rows = []
    for sub, mask in subsets.items():
        rr = r[mask]
        per_pair = rr.groupby("pair_id")
        for sc in scorers:
            m = ranking_metrics(rr[sc].to_numpy())
            pp = per_pair[sc].apply(lambda x: np.mean(1.0 / x)).to_numpy()
            r10 = per_pair[sc].apply(lambda x: np.mean(x <= 10)).to_numpy()
            lo, hi = bootstrap_ci(pp)
            lo10, hi10 = bootstrap_ci(r10)
            rows.append({"subset": sub, "scorer": sc, "pairs": int(per_pair.ngroups), "queries": len(rr), **m,
                         "MRR_ci_low": lo, "MRR_ci_high": hi, "R@10_ci_low": lo10, "R@10_ci_high": hi10,
                         "median_rank": float(np.median(rr[sc]))})
    rank_tab = pd.DataFrame(rows)
    rank_tab.to_csv(paths.RESULTS / "rq2_ranking.csv", index=False)

    # paired bootstrap of per-pair reciprocal rank
    comparisons = [(MAIN, bl) for bl in BASELINES] + [
        ("Logistic Regression", "FDA-style average"),
        (MAIN, "Logistic Regression"),
        (MAIN, "LightGBM (no Indian features)"),
        ("Logistic Regression", "Logistic Regression (no Indian features)")]
    prow = []
    for sub, mask in subsets.items():
        rr = r[mask]
        rrp = rr.groupby("pair_id")[scorers].agg(lambda x: np.mean(1.0 / x))
        for a, bb in comparisons:
            prow.append({"subset": sub, "model": a, "versus": bb, **paired_bootstrap(rrp[a], rrp[bb])})
    pb = pd.DataFrame(prow)
    pb.to_csv(paths.RESULTS / "rq2_paired_bootstrap.csv", index=False)

    # ---------------------------------------------------------------- classification
    pf = unit_features(t.stem_a, t.variant_a, t.stem_b, t.variant_b)
    ps = score_all(pf, meta)
    neg = q[~q.is_target].copy()
    neg["key"] = [unordered_key(*x) for x in neg[["stem_q", "variant_q", "stem_c", "variant_c"]].values]
    keep = ~neg["key"].duplicated()
    hard_s = qs.loc[neg.index[keep.to_numpy()]].reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    tunits = pd.concat([t[["stem_a", "variant_a"]].set_axis(["stem", "variant"], axis=1),
                        t[["stem_b", "variant_b"]].set_axis(["stem", "variant"], axis=1)]).drop_duplicates()
    test_stems = set(tunits.stem)
    pool = np.array([s for s in stems if s not in test_stems], dtype=object)
    rq, rc = [], []
    for u in tunits.itertuples(index=False):
        for s in pool[rng.choice(len(pool), RANDOM_NEG_PER_BRAND, replace=False)]:
            rq.append(u)
            rc.append(s)
    rf = unit_features([u.stem for u in rq], [u.variant for u in rq], rc, [""] * len(rc))
    rnd_s = score_all(rf, meta)
    crow = []
    for sub_name, pos_mask in (("all pairs", np.ones(len(t), bool)),
                               ("without same-drug pairs", ~t["same_drug_pair"].astype(bool).to_numpy())):
        for neg_name, ns in (("hard negatives (blocker distractors)", hard_s), ("random negatives", rnd_s)):
            for sc in scorers:
                y = np.r_[np.ones(pos_mask.sum()), np.zeros(len(ns))]
                s = np.r_[ps.loc[pos_mask, sc].to_numpy(), ns[sc].to_numpy()]
                thr = meta["thresholds"].get(sc)
                crow.append({"positive_set": sub_name, "negative_set": neg_name, "scorer": sc,
                             **classification_metrics(y, s, thr)})
    cls = pd.DataFrame(crow)
    cls.to_csv(paths.RESULTS / "rq2_classification.csv", index=False)

    # ---------------------------------------------------------------- per-pair scores
    lg = r.pivot_table(index="pair_id", columns="direction", values=MAIN)
    out = t[["pair_id", "sheet", "brand_a", "brand_b", "different_drug", "same_drug_pair",
             "indian_norm_changes", "use_kaggle_tasks"]].copy()
    for sc in scorers:
        out[f"score: {sc}"] = ps[sc].round(4).to_numpy()
    out[f"rank a->b ({MAIN})"] = out.pair_id.map(lg["a->b"])
    out[f"rank b->a ({MAIN})"] = out.pair_id.map(lg["b->a"])
    out["list_size_a->b"] = out.pair_id.map(r[r.direction == "a->b"].set_index("pair_id")["list_size"])
    out.to_csv(paths.RESULTS / "rq2_test_pair_scores.csv", index=False)

    # ---------------------------------------------------------------- SHAP (LightGBM, all features)
    model = joblib.load(MODELS / meta["files"][MAIN])
    explainer = shap.TreeExplainer(model)

    def shap_matrix(X):
        v = explainer.shap_values(X)
        return v[1] if isinstance(v, list) else v

    train = pd.read_parquet(paths.PROCESSED / "phase4_train_pairs.parquet")
    hard_f = qf.loc[neg.index[keep.to_numpy()]].reset_index(drop=True)
    hs = hard_f.sample(min(5000, len(hard_f)), random_state=SEED)
    sv_train = shap_matrix(train[FEATURES])
    sv_test = shap_matrix(pd.concat([pf[FEATURES], hs[FEATURES]], ignore_index=True))
    imp = pd.DataFrame({"feature": FEATURES, "group": [feature_group(f) for f in FEATURES],
                        "length_or_style": [f in LENGTH_STYLE_FEATURES for f in FEATURES],
                        "mean_abs_shap_train": np.abs(sv_train).mean(axis=0),
                        "mean_abs_shap_indian_test": np.abs(sv_test).mean(axis=0),
                        "mean_abs_shap_indian_positives": np.abs(sv_test[:len(pf)]).mean(axis=0)})
    imp["rank_train"] = imp.mean_abs_shap_train.rank(ascending=False).astype(int)
    imp["rank_indian_test"] = imp.mean_abs_shap_indian_test.rank(ascending=False).astype(int)
    imp = imp.sort_values("mean_abs_shap_indian_test", ascending=False)
    imp.to_csv(paths.RESULTS / "rq2_shap_importance.csv", index=False)
    grp = imp.groupby("group")[["mean_abs_shap_train", "mean_abs_shap_indian_test"]].sum()
    style_share = {c: float(imp.loc[imp.length_or_style, c].sum() / imp[c].sum())
                   for c in ("mean_abs_shap_train", "mean_abs_shap_indian_test")}

    sv_pos = sv_test[:len(pf)]
    expl = []
    for i, rec in enumerate(t.itertuples(index=False)):
        top = np.argsort(-np.abs(sv_pos[i]))[:3]
        expl.append({"pair_id": rec.pair_id, "brand_a": rec.brand_a, "brand_b": rec.brand_b,
                     "score": round(float(ps[MAIN].iloc[i]), 4),
                     **{f"reason_{k + 1}": f"{FEATURES[j]}={pf[FEATURES[j]].iloc[i]:.2f} "
                                           f"({'+' if sv_pos[i, j] >= 0 else '-'}{abs(sv_pos[i, j]):.2f})"
                        for k, j in enumerate(top)}})
    pd.DataFrame(expl).to_csv(paths.RESULTS / "rq2_test_pair_explanations.csv", index=False)

    # ---------------------------------------------------------------- figures
    FIG.mkdir(parents=True, exist_ok=True)
    a = rank_tab[rank_tab.subset == "all pairs"].set_index("scorer").loc[scorers]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    yv = np.arange(len(a))[::-1]
    ax.barh(yv, a.MRR, color=["0.75"] * len(BASELINES) + ["0.35"] * (len(scorers) - len(BASELINES)))
    ax.errorbar(a.MRR, yv, xerr=[a.MRR - a.MRR_ci_low, a.MRR_ci_high - a.MRR], fmt="none", ecolor="black",
                capsize=3, lw=1)
    ax.set_yticks(yv)
    ax.set_yticklabels(a.index)
    ax.set_xlabel("MRR (95% bootstrap CI over test pairs)")
    ax.set_title("Ranking the true LASA partner among each brand's candidates (161 Indian pairs)")
    plt.tight_layout()
    plt.savefig(FIG / "rq2_mrr.png", dpi=150)
    plt.close()
    top = imp.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.barh(top.feature, top.mean_abs_shap_indian_test,
            color=["0.2" if s else "0.6" for s in top.length_or_style], hatch=None)
    ax.set_xlabel("mean |SHAP| (Indian test pairs + hard negatives)")
    ax.set_title("LightGBM feature importance (dark = length/edge features)")
    plt.tight_layout()
    plt.savefig(FIG / "rq2_shap_importance.png", dpi=150)
    plt.close()

    # ---------------------------------------------------------------- report
    def rank_view(sub):
        v = rank_tab[rank_tab.subset == sub].set_index("scorer")
        v["MRR (95% CI)"] = [f"{m:.3f} ({lo:.3f}-{hi:.3f})" for m, lo, hi in zip(v.MRR, v.MRR_ci_low, v.MRR_ci_high)]
        return v[["MRR (95% CI)"] + [f"R@{k}" for k in K_VALUES] + ["median_rank"]].round(3).to_markdown()

    def cls_view(neg_name, sub="all pairs"):
        v = cls[(cls.negative_set == neg_name) & (cls.positive_set == sub)].set_index("scorer")
        return v[["ROC_AUC", "PR_AUC", "precision", "recall", "F1", "negatives"]].round(3).to_markdown()

    n_sub = {k: int(r[m].pair_id.nunique()) for k, m in subsets.items()}
    sizes = r.drop_duplicates("query_id").list_size
    cvm = pd.read_csv(paths.RESULTS / "phase4_cv_metrics.csv").set_index("scorer")
    allp = rank_tab[rank_tab.subset == "all pairs"].set_index("scorer")
    transfer = pd.DataFrame({
        "CV ROC-AUC (ISMP, international)": cvm["ROC_AUC"],
        "Indian test ROC-AUC vs hard negatives": cls[(cls.negative_set.str.startswith("hard"))
                                                     & (cls.positive_set == "all pairs")].set_index("scorer")["ROC_AUC"],
        "Indian test MRR": allp["MRR"]}).loc[scorers].round(3)
    lines = [
        "# Phase 4: Indian test set results (RQ2, RQ3)", "",
        "Generated by `scripts/phase4_evaluate.py`. All 161 Indian test pairs are scored directly from their "
        "published brand names (independent of blocking and of Kaggle matching). Models are trained only on "
        "ISMP positives with ISMP-name and Indian negatives; no test pair (either order) is in training.", "",
        "## RQ2: ranking the true partner (main result)", "",
        f"Each pair gives two queries (A→B, B→A): {len(sizes)} queries. The partner is ranked among the "
        "query's candidate list: catalogue names proposed by the Phase 2 blockers for that query (hard "
        "distractors), the other variants of the query's own stem, and the partner itself (always added). "
        f"List size: median {int(sizes.median())}, range {int(sizes.min())}-{int(sizes.max())}. "
        "Ties count half. CIs: 2,000 bootstrap resamples of test pairs.", "",
        f"### All pairs ({n_sub['all pairs']})", "", rank_view("all pairs"), "",
        f"### Without the 9 same-drug pairs ({n_sub['without same-drug pairs']})", "",
        rank_view("without same-drug pairs"), "",
        "### Paired bootstrap: difference in per-pair reciprocal rank", "",
        pb[pb.subset == "all pairs"].drop(columns="subset").round(3).to_markdown(index=False), "",
        "`p_le_0` = share of resamples where the first scorer is not better.", "",
        "## RQ2: classification (secondary)", "",
        "Positives: the 161 test pairs. Hard negatives: every distinct query-distractor pair from the ranking "
        f"lists. Random negatives: {RANDOM_NEG_PER_BRAND} random catalogue stems per test brand. Thresholds for "
        "P/R/F1 are the out-of-fold max-F1 thresholds from training (not chosen on the test set); with "
        "thousands of negatives per positive, precision at these thresholds is low by construction.", "",
        "### vs hard negatives", "", cls_view("hard negatives (blocker distractors)"), "",
        "### vs random negatives", "", cls_view("random negatives"), "",
        "## Transfer check (international ISMP → Indian names)", "",
        transfer.to_markdown(), "",
        "## RQ3: Indian-accent features", "",
        f"RQ3 subset: pairs where `indian_normalize()` changes at least one of the two stems: "
        f"{n_sub['RQ3 subset (Indian normalisation changes a name)']} of 161 pairs "
        "(the rules include very common rewrites such as c→k and doubled letters, so most names change).", "",
        rank_view("RQ3 subset (Indian normalisation changes a name)"), "",
        "Ablation (with vs without the 14 ind_* features), paired bootstrap of per-pair reciprocal rank:", "",
        pb[pb.versus.str.contains("no Indian")].round(3).to_markdown(index=False), "",
        "## SHAP (LightGBM, all features)", "",
        "Mean |SHAP| on the training pairs and on the Indian test evaluation set (161 positives + up to "
        "5,000 hard negatives). Full table: `results/rq2_shap_importance.csv`; per-pair reasons: "
        "`results/rq2_test_pair_explanations.csv`.", "",
        imp.head(15)[["feature", "group", "length_or_style", "mean_abs_shap_train", "mean_abs_shap_indian_test",
                      "rank_train", "rank_indian_test"]].round(4).to_markdown(index=False), "",
        "By feature group:", "", grp.round(4).to_markdown(), "",
        "### Shortcut check: length and edge features", "",
        f"Length/edge features ({', '.join(LENGTH_STYLE_FEATURES)}) carry "
        f"{style_share['mean_abs_shap_train']:.1%} of total mean |SHAP| on training pairs and "
        f"{style_share['mean_abs_shap_indian_test']:.1%} on the Indian test set. Ranks:", "",
        imp[imp.length_or_style][["feature", "rank_train", "rank_indian_test"]].to_markdown(index=False), "",
        "See also the style probe in `results/phase4_cv_report.md`.", ""]
    (paths.RESULTS / "rq2_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
