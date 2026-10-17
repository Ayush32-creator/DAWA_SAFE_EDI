"""Phase 4: pre-declared RQ2 revision (results/rq2_revision_plan.md), run once.

Experiment A  ISMP positives vs ISMP negatives only; LightGBM monotone constraints.
Experiment B  leave-one-source-out over the Indian pairs (4 folds); each fold trains on
              ISMP positives + other-fold Indian pairs vs ISMP negatives + Indian hard
              negatives, with A's settings, and scores the held-out fold.
Then, by the plan's fixed rule, the audit scorer (best pooled B MRR among the
baselines and the full-feature B models) and the runner-up are prepared for the
audit: models/phase4_audit_scorers.json (+ models/phase4_audit_*.joblib).

The evaluation sets (queries, distractors, hard and random negatives) are rebuilt with
the same code and seed as scripts/phase4_evaluate.py; the script checks that the
baseline metrics equal the original run's.

Output: results/rq2_revision_results.csv, rq2_revision_ablation.csv, rq2_revision_report.md

Run:  python scripts/phase4_revision.py
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from dawasafe.models.baselines import BASELINES, baseline_scores
from dawasafe.models.evaluate import build_queries, ranks, test_units
from dawasafe.models.metrics import (K_VALUES, best_f1_threshold, bootstrap_ci, classification_metrics,
                                     paired_bootstrap, ranking_metrics)
from dawasafe.models.pairdata import unit_features, unordered_key
from dawasafe.models.train import FEATURE_SETS, folds, make_model, oof_predict
from dawasafe.models.training_data import _excluded, test_exclusions
from dawasafe.pairs.query import CandidateIndex
from dawasafe.utils import paths

SEED = 42
RANDOM_NEG_PER_BRAND = 20          # as in phase4_evaluate.py
MODELS = paths.ROOT / "models"
FOLD_OF_SHEET = {"Medindia_2016": "Medindia", "Wal_2010": "Wal", "Paramathma_2015": "Paramathma",
                 "Hospital_List": "Hospital+Lancet", "Lancet_2024": "Hospital+Lancet"}
KINDS = {"lr": "Logistic Regression", "lgbm": "LightGBM"}
SUBSETS = ["all pairs", "without same-drug pairs", "RQ3 subset (Indian normalisation changes a name)"]


def model_name(kind, fset):
    return KINDS[kind] + ("" if fset == "full" else " (no Indian features)")


def fit_models(train: pd.DataFrame) -> dict:
    """All four models (lr/lgbm x full/no_indian) with the plan's settings (monotone LightGBM)."""
    y = train["label"].to_numpy()
    return {model_name(k, fs): make_model(k, cols, monotone=(k == "lgbm")).fit(train[cols], y)
            for k in KINDS for fs, cols in FEATURE_SETS.items()}


def predict(models: dict, f: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({n: m.predict_proba(f[FEATURE_SETS["full" if "no Indian" not in n else "no_indian"]])[:, 1]
                         for n, m in models.items()}, index=f.index)


def main() -> None:
    train0 = pd.read_parquet(paths.PROCESSED / "phase4_train_pairs.parquet")
    test = pd.read_csv(paths.GROUND_TRUTH / "indian_test_pairs.csv")
    t = test_units(test)
    t["fold"] = t["sheet"].map(FOLD_OF_SHEET)
    stems = pd.read_parquet(paths.PROCESSED / "stems.parquet", columns=["stem"])["stem"].astype(str).tolist()
    b = pd.read_parquet(paths.PROCESSED / "brands_clean.parquet", columns=["stem", "variant", "is_junk"])
    units = b.loc[~b.is_junk, ["stem", "variant"]].astype(str).drop_duplicates()
    del b

    # ---------------------------------------------------------------- evaluation sets (as phase4_evaluate.py)
    q = build_queries(t, stems, units, CandidateIndex(stems))
    qf = unit_features(q.stem_q, q.variant_q, q.stem_c, q.variant_c)
    pf = unit_features(t.stem_a, t.variant_a, t.stem_b, t.variant_b)
    neg = q[~q.is_target].copy()
    neg["key"] = [unordered_key(*x) for x in neg[["stem_q", "variant_q", "stem_c", "variant_c"]].values]
    hard_idx = neg.index[(~neg["key"].duplicated()).to_numpy()]
    hard_pair = q.loc[hard_idx, "pair_id"].to_numpy()
    rng = np.random.default_rng(SEED)
    tu = pd.concat([t[["stem_a", "variant_a", "pair_id"]].set_axis(["stem", "variant", "pair_id"], axis=1),
                    t[["stem_b", "variant_b", "pair_id"]].set_axis(["stem", "variant", "pair_id"], axis=1)]
                   ).drop_duplicates(subset=["stem", "variant"])
    test_stems = set(tu.stem)
    pool = np.array([s for s in stems if s not in test_stems], dtype=object)
    rq, rc, rpair = [], [], []
    for u in tu.itertuples(index=False):
        for s in pool[rng.choice(len(pool), RANDOM_NEG_PER_BRAND, replace=False)]:
            rq.append(u)
            rc.append(s)
            rpair.append(u.pair_id)
    rf = unit_features([u.stem for u in rq], [u.variant for u in rq], rc, [""] * len(rc))
    hf = qf.loc[hard_idx].reset_index(drop=True)
    fold_of_pair = t.set_index("pair_id")["fold"]

    # score tables: baselines + every run's models, aligned with q / t / hard / random rows
    S = {"q": baseline_scores(qf), "pos": baseline_scores(pf), "hard": baseline_scores(hf),
         "rand": baseline_scores(rf)}

    def add(prefix, scores):
        for k, v in scores.items():
            for c in v.columns:
                S[k][f"{prefix}: {c}"] = v[c].to_numpy()

    # original run (stored models, for the combined table)
    meta = json.loads((MODELS / "phase4_models.json").read_text(encoding="utf-8"))
    orig = {n: joblib.load(MODELS / f) for n, f in meta["files"].items()}
    add("original", {"q": predict(orig, qf), "pos": predict(orig, pf), "hard": predict(orig, hf),
                     "rand": predict(orig, rf)})

    # ---------------------------------------------------------------- experiment A
    trA = train0[train0.pair_source.str.startswith("ismp")].reset_index(drop=True)
    mA = fit_models(trA)
    add("A", {"q": predict(mA, qf), "pos": predict(mA, pf), "hard": predict(mA, hf), "rand": predict(mA, rf)})
    yA = trA.label.to_numpy()
    spA = folds(yA, trA.group.to_numpy())
    thrA = {}
    for k in KINDS:
        cols = FEATURE_SETS["full"]
        thrA[model_name(k, "full")] = best_f1_threshold(yA, oof_predict(k, trA[cols], yA, spA, monotone=(k == "lgbm")))

    # ---------------------------------------------------------------- experiment B
    ind_pos = pd.concat([t[["pair_id", "fold", "stem_a", "variant_a", "stem_b", "variant_b"]].reset_index(drop=True),
                         pf], axis=1)
    ind_pos["label"], ind_pos["pair_source"] = 1, "indian_positive"
    ind_pos["group"] = train0.group.max() + 1 + np.arange(len(ind_pos))
    base_B = train0[train0.pair_source.isin(["ismp_positive", "ismp_random", "ismp_hard", "indian_hard"])]
    outB = {k: [] for k in ("q", "pos", "hard", "rand")}
    fold_sizes = {}
    for fold in ["Medindia", "Wal", "Paramathma", "Hospital+Lancet"]:
        held = t[t.fold == fold]
        keys, _ = test_exclusions(held)
        unit_cols = ["stem_a", "variant_a", "stem_b", "variant_b"]
        other = ind_pos[(ind_pos.fold != fold)]
        other = other[[not _excluded(*r, keys) for r in other[unit_cols].values]]
        bb = base_B[[not _excluded(*r, keys) for r in base_B[unit_cols].values]]
        tr = pd.concat([bb, other], ignore_index=True)
        fold_sizes[fold] = {"held_out_pairs": len(held), "indian_positives_in_training": len(other),
                            "training_pairs": len(tr)}
        m = fit_models(tr)
        qm = q.pair_id.map(fold_of_pair).eq(fold).to_numpy()
        outB["q"].append(predict(m, qf[qm]))
        outB["pos"].append(predict(m, pf[(t.fold == fold).to_numpy()]))
        hm = pd.Series(hard_pair).map(fold_of_pair).eq(fold).to_numpy()
        outB["hard"].append(predict(m, hf[hm]))
        rm = pd.Series(rpair).map(fold_of_pair).eq(fold).to_numpy()
        outB["rand"].append(predict(m, rf[rm]))
    add("B", {k: pd.concat(v).sort_index() for k, v in outB.items()})

    # ---------------------------------------------------------------- metrics
    scorers = [c for c in S["q"].columns]
    r = ranks(pd.concat([q, S["q"]], axis=1), scorers)
    r = r.join(t.set_index("pair_id")[["same_drug_pair", "indian_norm_changes"]], on="pair_id")
    masks = {"all pairs": np.ones(len(r), bool), "without same-drug pairs": ~r.same_drug_pair.astype(bool).to_numpy(),
             SUBSETS[2]: r.indian_norm_changes.astype(bool).to_numpy()}
    pos_masks = {"all pairs": np.ones(len(t), bool), "without same-drug pairs": ~t.same_drug_pair.astype(bool).to_numpy()}
    rows = []
    for sub in SUBSETS[:2]:
        rr = r[masks[sub]]
        g = rr.groupby("pair_id")
        for sc in scorers:
            pp = g[sc].apply(lambda x: np.mean(1.0 / x)).to_numpy()
            lo, hi = bootstrap_ci(pp)
            run, name = (sc.split(": ", 1) if ": " in sc else ("baseline", sc))
            rec = {"subset": sub, "run": run, "scorer": name, "pairs": g.ngroups,
                   **ranking_metrics(rr[sc].to_numpy()), "MRR_ci_low": lo, "MRR_ci_high": hi}
            for nname, nkey in (("hard", "hard"), ("random", "rand")):
                pm = pos_masks[sub]
                y = np.r_[np.ones(pm.sum()), np.zeros(len(S[nkey]))]
                s = np.r_[S["pos"].loc[pm, sc].to_numpy(), S[nkey][sc].to_numpy()]
                cm = classification_metrics(y, s)
                rec[f"ROC_AUC_{nname}"], rec[f"PR_AUC_{nname}"] = cm["ROC_AUC"], cm["PR_AUC"]
            rows.append(rec)
    res = pd.DataFrame(rows)
    res.to_csv(paths.RESULTS / "rq2_revision_results.csv", index=False)

    # consistency check against the original run (baselines and original models must match)
    o = pd.read_csv(paths.RESULTS / "rq2_ranking.csv")
    o = o[o.subset == "all pairs"].set_index("scorer")["MRR"]
    chk = res[(res.subset == "all pairs")]
    for rec in chk.itertuples():
        key = rec.scorer if rec.run in ("baseline", "original") else None
        if key is not None and key in o.index:
            assert abs(o[key] - rec.MRR) < 1e-9, f"evaluation set differs from the original run: {key}"

    abl = []
    for run in ("original", "A", "B"):
        for sub in SUBSETS:
            rr = r[masks[sub]].groupby("pair_id")[scorers].agg(lambda x: np.mean(1.0 / x))
            for k in KINDS:
                full, noi = f"{run}: {model_name(k, 'full')}", f"{run}: {model_name(k, 'no_indian')}"
                abl.append({"run": run, "subset": sub, "model": KINDS[k], "pairs": len(rr),
                            "MRR_with_ind": float(rr[full].mean()), "MRR_without_ind": float(rr[noi].mean()),
                            **paired_bootstrap(rr[full], rr[noi])})
    abl = pd.DataFrame(abl)
    abl.to_csv(paths.RESULTS / "rq2_revision_ablation.csv", index=False)
    r.to_csv(paths.RESULTS / "rq2_revision_ranks.csv", index=False)

    # models vs the two strongest baselines (paired bootstrap of per-pair reciprocal rank; reporting only)
    vs = []
    for sub in SUBSETS[:2]:
        rr = r[masks[sub]].groupby("pair_id")[scorers].agg(lambda x: np.mean(1.0 / x))
        for mdl in ("A: LightGBM", "B: LightGBM", "B: Logistic Regression", "original: LightGBM"):
            for bl in ("FDA-style average", "Jaro-Winkler", "Levenshtein"):
                vs.append({"subset": sub, "model": mdl, "versus": bl, **paired_bootstrap(rr[mdl], rr[bl])})
    vs = pd.DataFrame(vs)
    vs.to_csv(paths.RESULTS / "rq2_revision_vs_baselines.csv", index=False)

    # ---------------------------------------------------------------- audit scorer (plan rule)
    allp = res[res.subset == "all pairs"]
    elig = allp[(allp.run == "baseline") | ((allp.run == "B") & allp.scorer.isin(list(KINDS.values())))]
    elig = elig.sort_values("MRR", ascending=False)
    chosen = elig.iloc[0]
    if chosen.run == "B":
        runner = elig[elig.run == "baseline"].iloc[0]
    else:
        runner = elig[(elig.run == "B") & (elig.scorer == "LightGBM")].iloc[0]

    full_tr = pd.concat([base_B, ind_pos], ignore_index=True)
    yF, gF = full_tr.label.to_numpy(), full_tr.group.to_numpy()
    spF = folds(yF, gF)
    audit = {"rule": "highest pooled leave-one-source-out MRR among the six baselines and the full-feature "
                     "B models (results/rq2_revision_plan.md)",
             "training_pairs": int(len(full_tr)), "positives": int(yF.sum())}
    for role, rec in (("main", chosen), ("runner_up", runner)):
        entry = {"run": rec.run, "scorer": rec.scorer, "loso_MRR": float(rec.MRR)}
        if rec.run == "B":
            kind = {v: k for k, v in KINDS.items()}[rec.scorer]
            cols = FEATURE_SETS["full"]
            m = make_model(kind, cols, monotone=(kind == "lgbm")).fit(full_tr[cols], yF)
            f = f"phase4_audit_{kind}.joblib"
            joblib.dump(m, MODELS / f)
            oof = oof_predict(kind, full_tr[cols], yF, spF, monotone=(kind == "lgbm"))
            entry.update(type="model", file=f, features=cols, threshold=best_f1_threshold(yF, oof))
        else:
            raw = BASELINES[rec.scorer](full_tr).to_numpy().reshape(-1, 1)
            cal = LogisticRegression().fit(raw, yF)
            p = cal.predict_proba(raw)[:, 1]
            entry.update(type="baseline", baseline=rec.scorer, calibration_coef=float(cal.coef_[0, 0]),
                         calibration_intercept=float(cal.intercept_[0]), threshold=best_f1_threshold(yF, p))
        audit[role] = entry
    (MODELS / "phase4_audit_scorers.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    # ---------------------------------------------------------------- report
    def table(sub):
        v = res[res.subset == sub].copy()
        v["MRR (95% CI)"] = [f"{m:.3f} ({lo:.3f}-{hi:.3f})" for m, lo, hi in zip(v.MRR, v.MRR_ci_low, v.MRR_ci_high)]
        cols = ["run", "scorer", "MRR (95% CI)"] + [f"R@{k}" for k in K_VALUES] + \
               ["ROC_AUC_hard", "PR_AUC_hard", "ROC_AUC_random", "PR_AUC_random"]
        return v[cols].round(3).to_markdown(index=False)

    lines = ["# Phase 4: RQ2 revision results (pre-declared experiments A and B)", "",
             "Generated by `scripts/phase4_revision.py`, following `results/rq2_revision_plan.md` "
             "(committed before this run). **Both experiments were designed after seeing the first test "
             "results** and were run once; the original run is kept alongside (`results/rq2_report.md`).", "",
             "- original: ISMP positives vs ISMP + Indian negatives (first run).",
             "- A: ISMP positives vs ISMP negatives only, monotone LightGBM. Scored on all 161 pairs.",
             "- B: leave-one-source-out (Medindia / Wal / Paramathma / Hospital+Lancet): ISMP positives + "
             "other-fold Indian pairs vs ISMP negatives + Indian hard negatives, A's settings; every pair is "
             "scored once, by the model that did not see its source.", "",
             "Fold sizes (B): " + "; ".join(f"{k}: {v['held_out_pairs']} held out, "
                                            f"{v['indian_positives_in_training']} Indian positives in training"
                                            for k, v in fold_sizes.items()), "",
             "Ranking: MRR (95% bootstrap CI over pairs) and Recall@K among each query's candidate list. "
             "ROC/PR-AUC: the 161 test pairs vs hard negatives (blocker distractors) and vs random negatives. "
             "Evaluation sets are identical to the original run (checked).", "",
             "## All 161 pairs", "", table("all pairs"), "",
             "## Without the 9 same-drug pairs (152)", "", table("without same-drug pairs"), "",
             "## Models vs the strongest baselines (paired bootstrap of per-pair reciprocal rank)", "",
             "`diff` = model − baseline; `p_le_0` = share of resamples where the model is not better. "
             "Added for reporting after the run; it does not change any model.", "",
             vs.round(3).to_markdown(index=False), "",
             "## RQ3 ablation (with vs without the 14 ind_* features)", "",
             "Paired bootstrap of per-pair reciprocal rank (`diff` = with − without).", "",
             abl.round(3).to_markdown(index=False), "",
             "## Audit scorer (rule fixed in the plan)", "",
             f"- Chosen: **{chosen.run if chosen.run != 'baseline' else 'baseline'}: {chosen.scorer}** "
             f"(pooled leave-one-source-out MRR {chosen.MRR:.3f}).",
             f"- Runner-up for the sensitivity audit: {runner.run}: {runner.scorer} (MRR {runner.MRR:.3f}).",
             f"- Thresholds (out-of-fold max F1 on the full training set): main "
             f"{audit['main']['threshold']:.3f}, runner-up {audit['runner_up']['threshold']:.3f}.", "",
             "Eligible scorers ranked by MRR:", "",
             elig[["run", "scorer", "MRR"]].round(3).to_markdown(index=False), ""]
    lines +=["A's out-of-fold max-F1 thresholds: " + ", ".join(f"{k} {v:.3f}" for k, v in thrA.items()), ""]
    (paths.RESULTS / "rq2_revision_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
