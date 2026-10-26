"""Phase 6, step 2: pharmacist ratings of the 200 form pairs vs the model.

Raters: every file results/phase6/pharmacist_ratings_rater*.xlsx and data/validation/ratings/*.xlsx
(sheet "Ratings" or the first sheet). Columns read (either naming is accepted):
    pair_id | confusable or could_be_confused (Yes / No / Unsure) | confusion_score_1to5 or how_likely_1_to_5
Brand names are matched to the hidden key (data/validation/pharmacist_form_key.csv) by pair_id only.

Reference label for the model comparison:
    one rater     that rater's Yes/No ("Unsure" left out). SINGLE-RATER: this is one person's judgement,
                  not a majority vote, and agreement (Fleiss' kappa) cannot be computed.
    >= 2 raters   majority vote of the Yes/No answers (ties and Unsure-only pairs left out);
                  Fleiss' kappa over Yes / No / Unsure on the pairs every rater answered.

Model: the Phase 4 audit scorer (score_main, LightGBM run B) and, for comparison, the runner-up
(score_runner_up, FDA-style average), both from the hidden key. Nothing is re-trained.
- threshold-free: ROC-AUC and PR-AUC of each score against the reference;
- at fixed thresholds (not tuned here): the audit threshold 0.342 (RQ1 "confusable") and the app's
  possible-confusion threshold 0.9 (config/rx_alerts.json): precision, recall, F1;
- Spearman correlation of the score with the rating (No = 0, Yes = the 1-5 score);
- share rated confusable per stratum (high / medium / low / critical);
- error analysis: false positives (score >= threshold, rated No) and false negatives (score below the
  threshold, rated Yes), with name-similarity descriptors and an automatic pattern flag
  "rhyme, different start" (no shared first letter, a shared ending of >= 3 letters, e.g.
  Hiprazole / Suprazole); the reason column is for the team.

Post-hoc sensitivity analysis (team request 2026-10-24, decided after seeing the ratings; reported
next to the main Yes/No result, never instead of it): only Yes with a score of 4-5 counts as
confusable; Yes with 2-3 counts as not confusable (a Yes without a score is left out). Same metrics,
same thresholds. Output: results/phase6/pharmacist_rating_sensitivity.csv.

The pairs were sampled by stratum (equal-sized strata, not in proportion to the market), so these
precision and recall values describe the form's sample, not the whole market. All pairs are blocking
candidates, so even "low" pairs look somewhat alike.

CIs: 95% percentile bootstrap over pairs (2,000 resamples, seed 42).

Output: results/phase6/pharmacist_rating_metrics.csv (main), pharmacist_rating_sensitivity.csv (post hoc),
        pharmacist_rating_report.md,
        pharmacist_rating_errors.csv (brand names, scores, ratings; no compositions)
Run:    python scripts/phase6_ratings.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from dawasafe.models.metrics import cluster_bootstrap_ci, fleiss_kappa
from dawasafe.utils import paths

OUT = paths.RESULTS / "phase6"
KEY = paths.DATA / "validation" / "pharmacist_form_key.csv"
THRESHOLDS = {"audit threshold 0.342": 0.3417, "app alert threshold 0.9": 0.9}
SCORES = {"score_main": "audit model (LightGBM)", "score_runner_up": "runner-up (FDA-style average)"}
SEED, N_BOOT = 42, 2000
YES, NO, UNSURE = "Yes", "No", "Unsure"


def rater_files() -> list:
    return sorted(OUT.glob("pharmacist_ratings_rater*.xlsx")) + sorted((paths.DATA / "validation" / "ratings").glob("*.xlsx"))


def read_rater(path) -> pd.DataFrame:
    """pair_id, answer (Yes / No / Unsure / ''), score (1-5 or NaN) for one rater file."""
    xl = pd.ExcelFile(path)
    d = xl.parse("Ratings" if "Ratings" in xl.sheet_names else xl.sheet_names[0], dtype=str).fillna("")
    ans = next(c for c in ("confusable", "could_be_confused") if c in d)
    sc = next((c for c in ("confusion_score_1to5", "how_likely_1_to_5") if c in d), None)
    a = d[ans].str.strip().str.capitalize().replace({"Y": YES, "N": NO})
    bad = sorted(set(a) - {YES, NO, UNSURE, ""})
    if bad:
        raise SystemExit(f"{path.name}: unexpected answers {bad}")
    score = pd.to_numeric(d[sc], errors="coerce") if sc else np.nan
    return pd.DataFrame({"pair_id": d.pair_id.str.strip(), "answer": a, "score": score})


def prf(y: np.ndarray, pred: np.ndarray) -> tuple[float, float, float]:
    tp = int((pred & y).sum())
    p = tp / pred.sum() if pred.sum() else np.nan
    r = tp / y.sum() if y.sum() else np.nan
    f = 2 * p * r / (p + r) if p and r and not np.isnan(p + r) else np.nan
    return p, r, f


def boot(df: pd.DataFrame, stat) -> tuple[float, float, float]:
    est = stat(df)
    lo, hi = cluster_bootstrap_ci(df, "pair_id", stat, n=N_BOOT, seed=SEED)
    return est, lo, hi


def descriptors(a: str, b: str) -> dict:
    a, b = a.lower(), b.lower()
    pre = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    suf = next((i for i, (x, y) in enumerate(zip(a[::-1], b[::-1])) if x != y), min(len(a), len(b)))
    return {"shared_prefix": pre, "shared_suffix": suf, "edit_similarity": round(Levenshtein.normalized_similarity(a, b), 3),
            "length_diff": abs(len(a) - len(b)), "same_first_letter": a[:1] == b[:1],
            "rhyme_different_start": pre == 0 and suf >= 3}


def main() -> None:
    files = rater_files()
    if not files:
        raise SystemExit("no rater files found")
    key = pd.read_csv(KEY)
    raters = {f.stem: read_rater(f) for f in files}
    for name, r in raters.items():
        unknown = set(r.pair_id) - set(key.pair_id)
        if unknown:
            raise SystemExit(f"{name}: pair_ids not in the key: {sorted(unknown)[:5]}")
    n_raters = len(raters)
    wide = key[["pair_id", "brand_a", "brand_b", "stratum", "score_main", "score_runner_up", "relation"]].copy()
    for name, r in raters.items():
        wide = wide.merge(r.rename(columns={"answer": f"ans_{name}", "score": f"score_{name}"}), on="pair_id", how="left")
    ans_cols = [f"ans_{n}" for n in raters]

    # post-hoc strict answers: Yes only with a score of 4-5; Yes with 2-3 -> No; Yes without a score -> left out
    for n in raters:
        a, s_ = wide[f"ans_{n}"], wide[f"score_{n}"]
        wide[f"strict_{n}"] = np.where(a == NO, NO, np.where((a == YES) & (s_ >= 4), YES,
                                       np.where((a == YES) & s_.between(1, 3), NO, "")))
    strict_cols = [f"strict_{n}" for n in raters]
    if n_raters == 1:
        wide["ref_strict"] = wide[strict_cols[0]].map({YES: 1, NO: 0})
    else:
        sy, sn = (wide[strict_cols] == YES).sum(axis=1), (wide[strict_cols] == NO).sum(axis=1)
        wide["ref_strict"] = np.where(sy > sn, 1, np.where(sn > sy, 0, np.nan))

    kappa = kappa_strict = np.nan
    if n_raters == 1:
        label_kind = "single rater (one licensed pharmacist): not a majority vote"
        wide["ref"] = wide[ans_cols[0]].map({YES: 1, NO: 0})
        wide["rating"] = np.where(wide[ans_cols[0]] == YES, wide[f"score_{list(raters)[0]}"], 0.0)
        wide.loc[wide[ans_cols[0]] != YES, "rating"] = np.where(wide.loc[wide[ans_cols[0]] != YES, ans_cols[0]] == NO, 0.0, np.nan)
    else:
        label_kind = f"majority vote of {n_raters} raters (ties and Unsure-only pairs left out)"
        yes = (wide[ans_cols] == YES).sum(axis=1)
        no = (wide[ans_cols] == NO).sum(axis=1)
        wide["ref"] = np.where(yes > no, 1, np.where(no > yes, 0, np.nan))
        sc = wide[[f"score_{n}" for n in raters]].where((wide[ans_cols] == YES).to_numpy(), 0.0)
        wide["rating"] = sc.mean(axis=1)
        full = wide[(wide[ans_cols] != "").all(axis=1)]
        counts = np.stack([(full[ans_cols] == c).sum(axis=1).to_numpy() for c in (YES, NO, UNSURE)], axis=1)
        kappa = fleiss_kappa(counts[:, counts.sum(axis=0) > 0])
        fs = wide[(wide[strict_cols] != "").all(axis=1)]
        cs = np.stack([(fs[strict_cols] == c).sum(axis=1).to_numpy() for c in (YES, NO)], axis=1)
        kappa_strict = fleiss_kappa(cs[:, cs.sum(axis=0) > 0])

    res = metrics(wide, "ref", n_raters, kappa)
    res.to_csv(OUT / "pharmacist_rating_metrics.csv", index=False)
    sens = metrics(wide, "ref_strict", n_raters, kappa_strict)
    sens.to_csv(OUT / "pharmacist_rating_sensitivity.csv", index=False)
    d = wide[wide.ref.notna()].copy()
    d["ref"] = d.ref.astype(int)
    report(d, res, sens, n_raters, label_kind)


def metrics(wide: pd.DataFrame, ref: str, n_raters: int, kappa: float) -> pd.DataFrame:
    """All model-vs-rating measures against the reference column ``ref`` (1 = confusable)."""
    d = wide[wide[ref].notna()].copy()
    d["ref"] = d[ref].astype(int)
    rows = [{"measure": "raters", "value": n_raters}, {"measure": "pairs with a reference label", "value": len(d)},
            {"measure": "share rated confusable", "value": d.ref.mean()},
            {"measure": "Fleiss' kappa", "value": kappa}]
    for col, name in SCORES.items():
        for m, fn in (("ROC-AUC", roc_auc_score), ("PR-AUC", average_precision_score)):
            est, lo, hi = boot(d, lambda x, fn=fn, col=col: fn(x.ref, x[col]) if x.ref.nunique() == 2 else np.nan)
            rows.append({"measure": f"{name}: {m}", "value": est, "ci_low": lo, "ci_high": hi})
        rho = spearmanr(d[col], d.rating, nan_policy="omit").statistic
        rows.append({"measure": f"{name}: Spearman rho with the rating (No = 0, Yes = 1-5)", "value": rho})
    for tname, t in THRESHOLDS.items():
        for k, m in enumerate(("precision", "recall", "F1")):
            est, lo, hi = boot(d, lambda x, k=k, t=t: prf(x.ref.to_numpy() == 1, x.score_main.to_numpy() >= t)[k])
            rows.append({"measure": f"audit model at {tname}: {m}", "value": est, "ci_low": lo, "ci_high": hi})
        rows.append({"measure": f"audit model at {tname}: pairs flagged", "value": int((d.score_main >= t).sum())})
    return pd.DataFrame(rows)


def fmt_cells(res: pd.DataFrame) -> list[str]:
    return [(f"{v:.3f} [{lo:.3f}, {hi:.3f}]" if pd.notna(lo) else
             ("–" if pd.isna(v) else (f"{int(v)}" if float(v).is_integer() else f"{v:.3f}")))
            for v, lo, hi in zip(res.value, res.get("ci_low", np.nan), res.get("ci_high", np.nan))]


def report(d: pd.DataFrame, res: pd.DataFrame, sens: pd.DataFrame, n_raters: int, label_kind: str) -> None:
    strata = d.groupby("stratum").agg(pairs=("ref", "size"), rated_confusable=("ref", "mean"),
                                      mean_score=("score_main", "mean")).reindex(["high", "medium", "low", "critical"])
    t = THRESHOLDS["audit threshold 0.342"]
    fp = d[(d.score_main >= t) & (d.ref == 0)].assign(error="false positive (model >= 0.342, rated No)")
    fn = d[(d.score_main < t) & (d.ref == 1)].assign(error="false negative (model < 0.342, rated Yes)")
    err = pd.concat([fp, fn])
    err = pd.concat([err.reset_index(drop=True),
                     pd.DataFrame([descriptors(a, b) for a, b in zip(err.brand_a, err.brand_b)])], axis=1)
    err["reason (team)"] = ""
    err = err.sort_values(["error", "score_main"], ascending=[True, False])
    err[["pair_id", "error", "brand_a", "brand_b", "stratum", "relation", "score_main", "score_runner_up", "rating",
         "shared_prefix", "shared_suffix", "edit_similarity", "length_diff", "same_first_letter", "rhyme_different_start",
         "reason (team)"]].to_csv(
        OUT / "pharmacist_rating_errors.csv", index=False)

    desc = err.groupby("error").agg(pairs=("pair_id", "size"), edit_similarity=("edit_similarity", "mean"),
                                    shared_prefix=("shared_prefix", "mean"), length_diff=("length_diff", "mean"),
                                    rhyme_different_start=("rhyme_different_start", "sum")).round(2)
    rhymes = err[err.rhyme_different_start & err.error.str.startswith("false negative")]
    curve = pd.DataFrame([{"threshold": t_, "flagged": int((d.score_main >= t_).sum()),
                           **dict(zip(("precision", "recall", "F1"), prf(d.ref.to_numpy() == 1, d.score_main.to_numpy() >= t_)))}
                          for t_ in (0.1, 0.2, 0.3417, 0.5, 0.7, 0.9)]).round(3)
    both = pd.DataFrame({"measure": res.measure, "main: Yes = confusable": fmt_cells(res)}).merge(
        pd.DataFrame({"measure": sens.measure, "post-hoc sensitivity: only scores 4-5 = confusable": fmt_cells(sens)}),
        on="measure", how="left")
    single = n_raters == 1
    lines = ["# Phase 6: pharmacist ratings vs the model" + (" (SINGLE RATER)" if single else ""), "",
             "Generated by `scripts/phase6_ratings.py`. Method and caveats in the script docstring.", ""]
    if single:
        lines += ["**Single-rater analysis.** One licensed pharmacist rated all 200 pairs. The reference label is this "
                  "one person's Yes/No, not a majority vote, and inter-rater agreement (Fleiss' kappa) cannot be "
                  "computed. No second rater (team decision 2026-10-26); the multi-rater code (kappa, majority vote) "
                  "is kept but unused.", ""]
    lines += [f"- Reference label: {label_kind}.",
              "- The rater answered Yes or No for every pair (no Unsure); a 1-5 score was given only for Yes.",
              "- Sample: 200 pairs stratified by model score (55 high >= 0.9, 55 medium 0.5-0.9, 55 low < 0.5, "
              "35 Critical-tier), not in proportion to the market; all are blocking candidates, so precision and "
              "recall describe this sample only.",
              "- Thresholds are the pre-set ones (audit 0.342, app 0.9); none was tuned on these ratings. "
              "config/rx_alerts.json is unchanged.", "",
              "## Results (value [95% CI, bootstrap over pairs])", "",
              "The main result is the Yes/No column. The second column is a **post-hoc sensitivity analysis**, decided "
              "after the ratings were seen: only Yes answers scored 4-5 count as confusable (Yes scored 2-3 counts as "
              "not confusable). It checks how much the results depend on what the rater meant by a low-scored Yes.", "",
              both.to_markdown(index=False), "",
              "## Share rated confusable by stratum", "", strata.round(3).to_markdown(), "",
              "## Precision / recall of the audit model at several thresholds (descriptive only, not for tuning "
              "on one rater)", "", curve.to_markdown(index=False), "",
              "## Errors at the audit threshold (0.342)", "",
              f"{len(fp)} false positives, {len(fn)} false negatives; list in `pharmacist_rating_errors.csv` "
              "(the `reason (team)` column is for the team's error analysis). Mean name-similarity descriptors:", "",
              desc.to_markdown(), "",
              f"**Names that rhyme but start with different letters** (no shared first letter, shared ending of 3 or "
              f"more letters): {len(rhymes)} of the {len(fn)} false negatives"
              + (f", e.g. {', '.join(f'{a} / {b}' for a, b in zip(rhymes.brand_a[:4], rhymes.brand_b[:4]))}"
                 if len(rhymes) else "")
              + ". The model's features weight the start of the name heavily (prefix features rank highest in the "
              "SHAP analysis), so rhyming pairs score low although the pharmacist judged them confusable. Suffix / "
              "rhyme features are future work; no features were added.", ""]
    (OUT / "pharmacist_rating_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
