"""Phase 6: the prescription checker on the real printed prescriptions.

Reported separately from the synthetic results (Phase 5) and never pooled with them. Printed
prescriptions only (data/prescriptions/real/printed/); the handwritten prescriptions are evaluated separately.

Steps
  ocr     Tesseract on data/prescriptions/real/printed/*.jpg -> data/prescriptions/ocr_real/tesseract/
          PaddleOCR runs in its own environment (same output format):
          .venv-paddle/Scripts/python scripts/phase5_ocr_paddle.py --dir data/prescriptions/real/printed
                                       --outdir data/prescriptions/ocr_real/paddleocr
  eval    metrics below -> results/phase6/real_rx_metrics.csv, results/phase6/real_rx_metrics.md;
          per-line and per-page detail (prescription content) -> data/prescriptions/real/eval/ (not in Git)

Labels: data/prescriptions/real/labels.xlsx (the team's master). The brand is corrected_brand if
filled, else brand_as_written. Its catalogue unit is parsed with the brand parser and must exist
*exactly* in the catalogue (no fuzzy step: a label is never "corrected" by the system under test).
line_category decides which metrics a line counts in (team decision 2026-10-24):
    medicine          all metrics
    non_medicine      not in brand-match accuracy; a match on it counts as a false match / false alarm
    handwritten_line, struck_through, unreadable   not in accuracy; a match on a handwritten or
                      struck-through brand is not counted as false (the brand is on the page)

Metrics, per OCR engine (the checker as evaluated in Phase 5: known confusions + possible
confusions, Critical only, at most 2 per medicine; brand-extension notes not included):
- catalogue coverage: share of medicine lines whose brand exists in the catalogue (no OCR involved;
  the catalogue is from about 2022, so newer brands cannot be matched by any engine).
- brand-name character accuracy: medicine lines; 1 - edit distance between the label brand and its
  best-aligned OCR substring (as scripts/phase5_ocr_eval.py, which uses whole printed lines).
- brand match (stem) and stem + variant: medicine lines whose brand is in the catalogue; the stem /
  resolved unit is among the checker's matches on that page.
- false matches per page: matched brands that are not a labelled brand on that page (OCR misreads
  matched to another catalogue brand, out-of-catalogue brands matched to a near name, non-medicine
  lines). Alerts on false matches are false alarms; their share of all alerts is reported.
- alerts per page and pages with any warning (alert burden, as Phase 5).
- known-pair alert recall: for medicine lines whose brand is in the known-confusion list (verified
  Indian pairs + ISMP pairs), the share of listed partners shown. "Model only" leaves the list out.
- known-pair alert precision: share of known-confusion alerts raised on a correctly read brand.
Error analysis of brand-match misses (medicine lines in the catalogue), per engine:
    brand not read     the brand is not in the OCR output (brand-name character accuracy < 0.8)
    line not found     read, but the best-aligned OCR segment is not accepted as a medicine line
                       by the line rules (dawasafe.rx.match.BrandMatcher.candidate)
    not matched        accepted as a medicine line, but matched to another brand or to none
Nothing in the checker is changed on these prescriptions (they are a test set).
Not evaluated: disambiguation (no ground truth for the intended drug) and the strip check.

Confidence intervals: 95% percentile bootstrap, 2,000 resamples, seed 42, resampling
prescriptions, not lines (dawasafe.models.metrics.cluster_bootstrap_ci). Some prescriptions are
repeat visits of the same patient, so even prescriptions are not fully independent.

Versions (team decision 2026-10-24):
  v1  the pre-declared medicine-line rules: the MAIN real-prescription result
      (results/phase6/real_rx_metrics.*, produced at commit 74800de; frozen, never overwritten).
  v2  general rules added after the error analysis of these same 39 prescriptions
      (dawasafe.rx.match docstring). Reported only next to v1, labelled "after error analysis
      (optimistic)": the rules were designed on these prescriptions, so v2 overestimates
      performance on new ones. Output: results/phase6/real_rx_v2_optimistic_metrics.*

  fresh  the fresh printed test set (data/prescriptions/real_v2/, 16 images collected after the app
      freeze; plan in results/paper/methods_notes.md section 8, written before the run). The FROZEN
      app version (commit 12b42d5) with the app's matching rules (BrandMatcher(app_rules=True),
      compositions=True). Run ONCE: the script checks that src/dawasafe and config/ are unchanged
      since 12b42d5, records the commit it ran at, and refuses to overwrite its output
      (results/phase6/real_rx_fresh_metrics.*). Bootstrap clusters: same-patient groups
      (FRESH_CLUSTERS) are resampled together. Every metric for all pages, prescriptions and bills.
      Alerts as in v1 (no brand-extension notes), plus one row counting them as the app shows them.

Run:  python scripts/real_rx_eval.py ocr
      python scripts/real_rx_eval.py eval --version v2      (v1 is frozen; the script refuses to overwrite it)
      python scripts/real_rx_eval.py ocr --set real_v2      (Tesseract; PaddleOCR: phase5_ocr_paddle.py --dir
                                                             data/prescriptions/real_v2/printed --outdir
                                                             data/prescriptions/ocr_real_v2/paddleocr)
      python scripts/real_rx_eval.py eval --set real_v2     (once)
"""
from __future__ import annotations

import json
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

from dawasafe.data.brand_parser import parse_name
from dawasafe.models.metrics import cluster_bootstrap_ci
from dawasafe.rx.alerts import KNOWN, load_alert_index
from dawasafe.rx.match import BrandMatcher
from dawasafe.rx.pipeline import check_prescription
from dawasafe.utils import paths

REAL = paths.DATA / "prescriptions" / "real"
IMAGES = REAL / "printed"
OCR_REAL = paths.DATA / "prescriptions" / "ocr_real"
DETAIL = REAL / "eval"
OUT = paths.RESULTS / "phase6"
ENGINES = ["paddleocr", "tesseract"]
ON_PAGE = {"medicine", "handwritten_line", "struck_through", "unreadable"}   # a match on these is not false
SEED, N_BOOT = 42, 2000

FRESH = paths.DATA / "prescriptions" / "real_v2"
OCR_FRESH = paths.DATA / "prescriptions" / "ocr_real_v2"
FROZEN_COMMIT = "12b42d5936cffe8486693b8245618763cf33593a"
# same-patient groups, resampled together (team decision 2026-10-26, before the run)
FRESH_CLUSTERS = {"new_009": "patient_1", "new_011": "patient_1", "new_012": "patient_1",
                  "new_008": "patient_2", "new_010": "patient_2"}
FRESH_BILLS = {"new_004", "new_011", "new_012", "new_013", "new_016"}   # pharmacy / hospital bills
IMG_EXTS = (".jpg", ".jpeg")


def char_accuracy(truth: str, segments: list[str]) -> float:
    """1 - edit distance between ``truth`` and its best-aligned OCR substring (case-insensitive)."""
    t = truth.lower()
    best = 0.0
    for s in segments:
        s = s.lower()
        al = fuzz.partial_ratio_alignment(t, s)
        if al is None:
            continue
        sub = s[al.dest_start:al.dest_end]
        best = max(best, max(0.0, 1.0 - Levenshtein.distance(t, sub) / max(len(t), 1)))
    return best


def load_labels(folder=REAL) -> pd.DataFrame:
    d = pd.read_excel(folder / "labels.xlsx", sheet_name="Labels", dtype=str).fillna("")
    d = d[~d.notes.str.lower().str.strip().str.startswith("remove")].copy()
    d["line_no"] = d.line_no.astype(float).astype(int)
    d["brand"] = np.where(d.corrected_brand.str.strip() != "", d.corrected_brand, d.brand_as_written).astype(str)
    return d


def label_units(d: pd.DataFrame, matcher: BrandMatcher, index) -> pd.DataFrame:
    """Catalogue stem / resolved unit of each label brand; exact lookup only."""
    stems, units, inc = [], [], []
    for b in d.brand:
        p = parse_name(b)
        stem, var = p["stem"], p["variant"]
        if stem not in matcher.index and not var and (sp := matcher.split_suffix(stem)):
            stem, var = sp
        ok = stem in matcher.index
        stems.append(stem)
        units.append(index.resolve_variant(stem, var)[0] if ok else var)
        inc.append(ok)
    return d.assign(stem=stems, unit_variant=units, in_catalogue=inc)


def evaluate_page(lab: pd.DataFrame, segments: list[dict], matcher: BrandMatcher, index,
                  app: bool = False) -> tuple[list[dict], dict]:
    """Per-line rows and the per-page row for one prescription and one engine.

    ``app=True`` (fresh set): composition lines are recognised as in the app, and the page row
    also counts the alerts the app shows (``extensions=True``: warnings plus "Check the suffix" notes)."""
    texts = [s["text"] for s in segments]
    kw = {"compositions": True} if app else {}
    rep = check_prescription(segments, matcher, index, use_known=True, policy="tiered", **kw)
    rep_model = check_prescription(segments, matcher, index, use_known=False, policy="tiered", **kw)
    stems = {r.medicine.stem for r in rep.medicines}
    units = {(r.medicine.stem, r.medicine.variant) for r in rep.medicines}
    on_page = set(lab[lab.line_category.isin(ON_PAGE) & lab.in_catalogue].stem)

    lines = []
    for r in lab.itertuples(index=False):
        row = {"rx_id": r.rx_id, "line_no": r.line_no, "line_category": r.line_category, "brand": r.brand,
               "in_catalogue": r.in_catalogue, "char_acc": char_accuracy(r.brand, texts),
               "brand_hit": r.in_catalogue and r.stem in stems,
               "unit_hit": r.in_catalogue and (r.stem, r.unit_variant) in units,
               "known_expected": 0, "known_shown": 0, "known_shown_model": 0}
        if r.line_category == "medicine" and r.in_catalogue:
            partners = {(ps, pv) for _, ps, pv, _ in index.known.get(r.stem, [])
                        if ps and (ps, pv) != (r.stem, r.unit_variant)}
            for rp, key in ((rep, "known_shown"), (rep_model, "known_shown_model")):
                shown = {(p.stem, p.variant) for m in rp.medicines if m.medicine.stem == r.stem for p in m.partners}
                shown_stems = {s for s, _ in shown}
                row[key] = sum((ps in shown_stems) if ps != r.stem else ((ps, pv) in shown) for ps, pv in partners)
            row["known_expected"] = len(partners)
        lines.append(row)

    false = [m for m in rep.medicines if m.medicine.stem not in on_page]
    known_alerts = [(m, p) for m in rep.medicines for p in m.warnings if p.alert_type == KNOWN]
    page = {"rx_id": lab.rx_id.iloc[0], "matches": len(rep.medicines), "false_matches": len(false),
            "alerts": sum(len(m.warnings) for m in rep.medicines),
            "alerts_on_false_matches": sum(len(m.warnings) for m in false),
            "any_warning": bool(rep.flagged), "medicines_flagged": len(rep.flagged),
            "known_alerts": len(known_alerts),
            "known_alerts_correct_brand": sum(m.medicine.stem in on_page for m, _ in known_alerts)}
    if app:
        rep_app = check_prescription(segments, matcher, index, use_known=True, policy="tiered",
                                     extensions=True, compositions=True)
        page["alerts_app"] = sum(len(m.warnings) + len(m.notes) for m in rep_app.medicines)
    return lines, page


def miss_reason(brand: str, char_acc: float, segments: list[dict], matcher: BrandMatcher) -> str:
    """Why a medicine line in the catalogue was not matched (see the docstring)."""
    if char_acc < 0.8:
        return "brand not read"
    best = max(segments, key=lambda s: fuzz.partial_ratio(brand.lower(), s["text"].lower()))
    return "line not found" if matcher.candidate(best["text"]) is None else "not matched"


def ci(df: pd.DataFrame, num: str, den: str | None = None, cluster: str = "rx_id") -> tuple[float, float, float]:
    """Point estimate (pooled ratio, or mean when ``den`` is None) and bootstrap CI over prescriptions."""
    def stat(x):
        if den is None:
            return float(x[num].mean())
        s = x[den].sum()
        return float(x[num].sum() / s) if s else np.nan
    est = stat(df)
    if df.empty or np.isnan(est):
        return est, np.nan, np.nan
    lo, hi = cluster_bootstrap_ci(df, cluster, stat, n=N_BOOT, seed=SEED)
    return est, lo, hi


def cmd_ocr(fresh: bool = False) -> None:
    from dawasafe.rx.ocr import TesseractEngine
    eng, out = TesseractEngine(), (OCR_FRESH if fresh else OCR_REAL) / "tesseract"
    out.mkdir(parents=True, exist_ok=True)
    src = FRESH / "printed" if fresh else IMAGES
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXTS)
    for p in files:
        f = out / f"{p.stem}.json"
        if f.exists():
            continue
        t = time.time()
        segs = eng.read(p)
        f.write_text(json.dumps({"segments": segs, "seconds": time.time() - t}, ensure_ascii=False), encoding="utf-8")
    print(f"tesseract: {len(files)} images -> {out}")


def cmd_eval(version: str) -> None:
    prefix = {"v1": "real_rx", "v2": "real_rx_v2_optimistic"}[version]
    if version == "v1" and (OUT / "real_rx_metrics.csv").exists():
        raise SystemExit("version 1 results are frozen (commit 74800de); use --version v2")
    syn_dir = paths.RESULTS if version == "v1" else paths.RESULTS / "phase5_v2"
    stems = pd.read_parquet(paths.PROCESSED / "stems.parquet", columns=["stem"])["stem"].astype(str).tolist()
    index = load_alert_index(paths.PROCESSED)
    matcher = BrandMatcher(stems, index.unit_suffixes())
    labels = label_units(load_labels(), matcher, index)
    labels = labels[labels.type == "printed"]        # handwritten prescriptions are evaluated separately
    ids = sorted(labels.rx_id.unique())
    have = sorted(p.stem for p in IMAGES.glob("*.jpg"))
    if ids != have:
        raise SystemExit(f"labels and images differ: {sorted(set(ids) ^ set(have))}")

    all_lines, all_pages, rows = [], [], []
    for eng in ENGINES:
        miss = [i for i in ids if not (OCR_REAL / eng / f"{i}.json").exists()]
        if miss:
            raise SystemExit(f"{eng}: OCR output missing for {len(miss)} images (run the ocr step)")
        L, P = [], []
        for rid in ids:
            res = json.loads((OCR_REAL / eng / f"{rid}.json").read_text(encoding="utf-8"))
            lines, page = evaluate_page(labels[labels.rx_id == rid], res["segments"], matcher, index)
            for ln in lines:
                ln["miss_reason"] = (miss_reason(ln["brand"], ln["char_acc"], res["segments"], matcher)
                                     if ln["line_category"] == "medicine" and ln["in_catalogue"] and not ln["brand_hit"]
                                     else "")
            L += lines
            P.append({**page, "seconds": res["seconds"]})
        L, P = pd.DataFrame(L).assign(engine=eng), pd.DataFrame(P).assign(engine=eng)
        all_lines.append(L)
        all_pages.append(P)

        med = L[L.line_category == "medicine"]
        medc = med[med.in_catalogue]
        P = P.assign(one=1)
        for metric, df, num, den, n in [
            ("catalogue coverage (medicine lines)", med.assign(x=med.in_catalogue.astype(int), one=1), "x", "one", len(med)),
            ("brand-name character accuracy", med, "char_acc", None, len(med)),
            ("brand match, stem", medc.assign(x=medc.brand_hit.astype(int), one=1), "x", "one", len(medc)),
            ("brand match, stem + variant", medc.assign(x=medc.unit_hit.astype(int), one=1), "x", "one", len(medc)),
            ("false matches per page", P, "false_matches", None, len(P)),
            ("alerts per page", P, "alerts", None, len(P)),
            ("share of alerts on false matches", P, "alerts_on_false_matches", "alerts", int(P.alerts.sum())),
            ("pages with any warning", P.assign(x=P.any_warning.astype(int)), "x", None, len(P)),
            ("known-pair alert recall, with list", medc, "known_shown", "known_expected", int(medc.known_expected.sum())),
            ("known-pair alert recall, model only", medc, "known_shown_model", "known_expected", int(medc.known_expected.sum())),
            ("known-pair alert precision", P, "known_alerts_correct_brand", "known_alerts", int(P.known_alerts.sum())),
            ("seconds per image", P, "seconds", None, len(P)),
        ]:
            est, lo, hi = ci(df, num, den)
            rows.append({"engine": eng, "metric": metric, "n": n, "value": est, "ci_low": lo, "ci_high": hi})

    res = pd.DataFrame(rows)
    lines_df = pd.concat(all_lines, ignore_index=True)
    miss = lines_df[lines_df.miss_reason != ""]
    reasons = pd.crosstab(miss.miss_reason, miss.engine).reindex(
        ["brand not read", "line not found", "not matched"], fill_value=0)
    reasons.loc["total misses"] = reasons.sum()
    OUT.mkdir(parents=True, exist_ok=True)
    DETAIL.mkdir(parents=True, exist_ok=True)
    reasons.to_csv(OUT / f"{prefix}_miss_reasons.csv")
    res.to_csv(OUT / f"{prefix}_metrics.csv", index=False)
    lines_df.to_csv(DETAIL / f"{prefix}_per_line.csv", index=False)
    pd.concat(all_pages, ignore_index=True).to_csv(DETAIL / f"{prefix}_per_page.csv", index=False)

    cats = labels.line_category.value_counts()
    syn = pd.read_csv(syn_dir / "phase5_ocr_comparison.csv")
    syn = syn[(syn.engine.isin(ENGINES)) & (syn.difficulty == "all")].set_index("engine")
    tab = res.assign(cell=[f"{v:.3f} [{lo:.3f}, {hi:.3f}]" if not np.isnan(lo) else ("–" if np.isnan(v) else f"{v:.3f}")
                           for v, lo, hi in zip(res.value, res.ci_low, res.ci_high)])
    piv = tab.pivot(index="metric", columns="engine", values="cell").reindex(tab.metric.unique())
    piv.insert(0, "n (PaddleOCR / Tesseract)",
               [" / ".join(str(int(tab[(tab.metric == m) & (tab.engine == e)].n.iloc[0])) for e in ENGINES)
                for m in piv.index])
    head = ["# Phase 6: prescription checker on real printed prescriptions (version 1, main result)", ""]
    if version == "v2":
        v1 = pd.read_csv(OUT / "real_rx_metrics.csv")
        both = v1.merge(res, on=["engine", "metric"], suffixes=("_v1", "_v2"))
        cmp_ = both.assign(**{"version 1 (main)": [f"{v:.3f}" for v in both.value_v1],
                              "version 2 (optimistic)": [f"{v:.3f}" for v in both.value_v2]})
        head = ["# Phase 6: real printed prescriptions, version 2 rules: after error analysis (optimistic)", "",
                "**Not the main result.** The version 2 medicine-line rules were written after the error analysis of "
                "these same 39 prescriptions, so these numbers overestimate performance on new prescriptions. The "
                "main result is version 1 (`real_rx_metrics.md`, pre-declared rules).", "",
                "## Version 1 vs version 2 (same prescriptions, same labels, same OCR output)", "",
                cmp_[["engine", "metric", "version 1 (main)", "version 2 (optimistic)"]].to_markdown(index=False), ""]
    lines = head + [
        "Generated by `scripts/real_rx_eval.py`. Real prescriptions only; synthetic results are in "
        "`results/phase5_*` and are never pooled with these. Printed prescriptions only; handwritten prescriptions are reported separately. "
        "Metric definitions are in the script docstring.", "",
        f"- Prescriptions: {len(ids)}; label lines: {len(labels)} "
        f"({', '.join(f'{k} {v}' for k, v in cats.items())}).",
        "- Labels: AI-drafted from the images (no OCR, app or brand database); the 32 low-confidence rows were "
        "verified by one team member; a random spot-check of 30 high-confidence rows (seed 42) found 30/30 correct. "
        "See `results/paper/methods_notes.md` section 8.",
        "- Checker: the Phase 5 policy (known confusions + possible confusions, Critical only, at most 2 per "
        "medicine; config/rx_alerts.json). Not tuned on these prescriptions.",
        "- 95% CIs: bootstrap over prescriptions (2,000 resamples, seed 42). Some prescriptions are repeat visits "
        "of the same patient, so the intervals may be too narrow.",
        "- Not evaluated: disambiguation (no ground truth for the intended drug), strip check.", "",
        "## Results (value [95% CI])", "", piv.to_markdown(), "",
        "## Why medicine lines in the catalogue were not matched (number of lines)", "",
        ("Definitions in the script docstring. Nothing was changed in the checker on these prescriptions."
         if version == "v1" else "Definitions in the script docstring. Misses left after the version 2 rules."), "",
        reasons.to_markdown(), "",
        f"## Synthetic benchmark for comparison (Phase 5, 100 images, all difficulty levels, {version} rules; "
        "not pooled)", "",
        "Character accuracy there is on whole printed medicine lines, here on brand names only.", "",
        syn[["images", "char_acc", "brand_acc", "unit_acc", "extra_matches_per_page", "sec_per_image"]].round(3).to_markdown(),
        ""]
    (OUT / f"{prefix}_metrics.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def frozen_check() -> str:
    """Stop unless the checker code and config equal the frozen app commit; return the HEAD commit."""
    def git(*a):
        return subprocess.run(["git", *a], cwd=paths.ROOT, capture_output=True, text=True)
    d = git("diff", "--stat", FROZEN_COMMIT, "--", "src/dawasafe", "config")
    if d.returncode != 0 or d.stdout.strip():
        raise SystemExit(f"src/dawasafe or config/ differ from the frozen app {FROZEN_COMMIT[:7]}:\n{d.stdout}{d.stderr}")
    return git("rev-parse", "HEAD").stdout.strip()


def metric_rows(L: pd.DataFrame, P: pd.DataFrame, cluster: str, app: bool = False) -> list[tuple]:
    """(metric, value, ci_low, ci_high, n) for one engine and one set of pages (same metrics as v1)."""
    med = L[L.line_category == "medicine"]
    medc = med[med.in_catalogue]
    P = P.assign(one=1)
    spec = [
        ("catalogue coverage (medicine lines)", med.assign(x=med.in_catalogue.astype(int), one=1), "x", "one", len(med)),
        ("brand-name character accuracy", med, "char_acc", None, len(med)),
        ("brand match, stem", medc.assign(x=medc.brand_hit.astype(int), one=1), "x", "one", len(medc)),
        ("brand match, stem + variant", medc.assign(x=medc.unit_hit.astype(int), one=1), "x", "one", len(medc)),
        ("false matches per page", P, "false_matches", None, len(P)),
        ("alerts per page", P, "alerts", None, len(P)),
        ("share of alerts on false matches", P, "alerts_on_false_matches", "alerts", int(P.alerts.sum())),
        ("pages with any warning", P.assign(x=P.any_warning.astype(int)), "x", None, len(P)),
        ("known-pair alert recall, with list", medc, "known_shown", "known_expected", int(medc.known_expected.sum())),
        ("known-pair alert recall, model only", medc, "known_shown_model", "known_expected", int(medc.known_expected.sum())),
        ("known-pair alert precision", P, "known_alerts_correct_brand", "known_alerts", int(P.known_alerts.sum())),
        ("seconds per image", P, "seconds", None, len(P)),
    ]
    if app:
        spec.insert(6, ("alerts per page as shown in the app (incl. brand-extension notes)", P, "alerts_app", None, len(P)))
    return [(m, *ci(df, num, den, cluster), n) for m, df, num, den, n in spec]


def cmd_eval_fresh() -> None:
    """The fresh printed set with the frozen app (see the docstring). Runs once."""
    prefix = "real_rx_fresh"
    if (OUT / f"{prefix}_metrics.csv").exists():
        raise SystemExit("the fresh-set evaluation has already been run; it is never re-run or overwritten")
    commit = frozen_check()
    stems = pd.read_parquet(paths.PROCESSED / "stems.parquet", columns=["stem"])["stem"].astype(str).tolist()
    index = load_alert_index(paths.PROCESSED)
    matcher = BrandMatcher(stems, index.unit_suffixes(), index.stem_ingredients(), app_rules=True)
    labels = label_units(load_labels(FRESH), matcher, index)
    ids = sorted(labels.rx_id.unique())
    have = sorted(p.stem for p in (FRESH / "printed").iterdir() if p.suffix.lower() in IMG_EXTS)
    if ids != have:
        raise SystemExit(f"labels and images differ: {sorted(set(ids) ^ set(have))}")

    def doc(r):
        return "bill" if r in FRESH_BILLS else "prescription"

    def clus(r):
        return FRESH_CLUSTERS.get(r, r)

    all_lines, all_pages, rows = [], [], []
    for eng in ENGINES:
        miss = [i for i in ids if not (OCR_FRESH / eng / f"{i}.json").exists()]
        if miss:
            raise SystemExit(f"{eng}: OCR output missing for {len(miss)} images (run the ocr step)")
        L, P = [], []
        for rid in ids:
            res = json.loads((OCR_FRESH / eng / f"{rid}.json").read_text(encoding="utf-8"))
            lines, page = evaluate_page(labels[labels.rx_id == rid], res["segments"], matcher, index, app=True)
            for ln in lines:
                ln["miss_reason"] = (miss_reason(ln["brand"], ln["char_acc"], res["segments"], matcher)
                                     if ln["line_category"] == "medicine" and ln["in_catalogue"] and not ln["brand_hit"]
                                     else "")
            L += lines
            P.append({**page, "seconds": res["seconds"]})
        L = pd.DataFrame(L).assign(engine=eng)
        P = pd.DataFrame(P).assign(engine=eng)
        for df in (L, P):
            df["doc_type"] = df.rx_id.map(doc)
            df["cluster"] = df.rx_id.map(clus)
        all_lines.append(L)
        all_pages.append(P)
        for subset in ("all", "prescription", "bill"):
            Ls, Ps = (L, P) if subset == "all" else (L[L.doc_type == subset], P[P.doc_type == subset])
            for metric, v, lo, hi, n in metric_rows(Ls, Ps, "cluster", app=True):
                rows.append({"engine": eng, "subset": subset, "metric": metric, "n": n,
                             "value": v, "ci_low": lo, "ci_high": hi})

    res = pd.DataFrame(rows)
    lines_df = pd.concat(all_lines, ignore_index=True)
    miss = lines_df[lines_df.miss_reason != ""]
    reasons = pd.crosstab(miss.miss_reason, miss.engine).reindex(
        ["brand not read", "line not found", "not matched"], fill_value=0).reindex(columns=ENGINES, fill_value=0)
    reasons.loc["total misses"] = reasons.sum()
    OUT.mkdir(parents=True, exist_ok=True)
    (FRESH / "eval").mkdir(parents=True, exist_ok=True)
    res.assign(commit=commit).to_csv(OUT / f"{prefix}_metrics.csv", index=False)
    reasons.to_csv(OUT / f"{prefix}_miss_reasons.csv")
    lines_df.to_csv(FRESH / "eval" / f"{prefix}_per_line.csv", index=False)
    pd.concat(all_pages, ignore_index=True).to_csv(FRESH / "eval" / f"{prefix}_per_page.csv", index=False)

    def cell(v, lo, hi):
        return "–" if np.isnan(v) else (f"{v:.3f}" if np.isnan(lo) else f"{v:.3f} [{lo:.3f}, {hi:.3f}]")
    tab = res.assign(cell=[cell(*t) for t in zip(res.value, res.ci_low, res.ci_high)])
    blocks = []
    for eng in ENGINES:
        t = tab[tab.engine == eng]
        piv = t.pivot(index="metric", columns="subset", values="cell").reindex(t.metric.unique())[
            ["all", "prescription", "bill"]]
        piv.insert(0, "n (all / Rx / bill)", [" / ".join(str(int(t[(t.metric == m) & (t.subset == s)].n.iloc[0]))
                                                       for s in ("all", "prescription", "bill")) for m in piv.index])
        blocks += [f"### {'PaddleOCR (main)' if eng == 'paddleocr' else 'Tesseract'}", "", piv.to_markdown(), ""]
    v1 = pd.read_csv(OUT / "real_rx_metrics.csv")
    v2 = pd.read_csv(OUT / "real_rx_v2_optimistic_metrics.csv")
    fr = res[res.subset == "all"]
    key = ["brand-name character accuracy", "brand match, stem", "brand match, stem + variant",
           "false matches per page", "alerts per page", "share of alerts on false matches"]
    cmp_rows = []
    for eng in ENGINES:
        for m in key:
            def g(d):
                return d[(d.engine == eng) & (d.metric == m)].value.iloc[0]
            cmp_rows.append({"engine": eng, "metric": m, "v1 on the 39 (main)": f"{g(v1):.3f}",
                             "v2 on the 39 (optimistic)": f"{g(v2):.3f}", "fresh 16 (frozen app)": f"{g(fr):.3f}"})
    cats = labels.line_category.value_counts()
    n_clusters = len({clus(r) for r in ids})
    out = [
        "# Phase 6: fresh printed test set, an independent check of the final app", "",
        f"Generated once by `scripts/real_rx_eval.py eval --set real_v2` at commit `{commit[:7]}`; checker code and "
        f"config identical to the frozen app version `{FROZEN_COMMIT[:7]}` (checked before the run). Plan written "
        "before the run: `results/paper/methods_notes.md` section 8. Not re-run; nothing was fixed on this set.", "",
        f"- Images: {len(ids)} printed ({len(ids) - len(FRESH_BILLS)} prescriptions, {len(FRESH_BILLS)} pharmacy/hospital "
        f"bills), collected after the app freeze; none was used in development. Label lines: {len(labels)} "
        f"({', '.join(f'{k} {v}' for k, v in cats.items())}); drafted from the images by eye (no OCR, app or brand "
        "database), all rows verified by one team member.",
        "- Checker: the app's matching rules (`app_rules=True`, composition lines) and the Phase 5 alert policy "
        "(`config/rx_alerts.json`). Alerts counted as in version 1 (no brand-extension notes), plus one row as the "
        "app shows them.",
        f"- 95% CIs: bootstrap over {n_clusters} clusters (2,000 resamples, seed 42): prescriptions, with two "
        "same-patient groups resampled together (new_009/new_011/new_012; new_008/new_010). With this few "
        "pages the intervals are wide; the prescription/bill split is descriptive.",
        "- Real prescriptions only; never pooled with the 39 or with the synthetic pages.", "",
        "## Next to the 39 real prescriptions (all pages)", "",
        "The 39 and the fresh 16 are different prescriptions, so this is a side-by-side, not a paired comparison. "
        "v1 is the main result on the 39; v2 is optimistic (rules written after its error analysis); the fresh "
        "set uses the frozen app (v2 rules plus the app rules), unseen during development.", "",
        pd.DataFrame(cmp_rows).to_markdown(index=False), "",
        "## Results (value [95% CI])", "", *blocks,
        "## Why medicine lines in the catalogue were not matched (number of lines, all pages)", "",
        "Definitions in the script docstring.", "", reasons.to_markdown(), ""]
    (OUT / f"{prefix}_metrics.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    fresh = "--set" in sys.argv and sys.argv[sys.argv.index("--set") + 1] == "real_v2"
    if sys.argv[1] == "ocr":
        cmd_ocr(fresh)
    elif fresh:
        cmd_eval_fresh()
    else:
        cmd_eval(sys.argv[sys.argv.index("--version") + 1] if "--version" in sys.argv else "v1")
