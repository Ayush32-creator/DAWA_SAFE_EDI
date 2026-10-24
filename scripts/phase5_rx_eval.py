"""Phase 5c: evaluate the prescription checker (matching -> alerts -> context) on synthetic prescriptions.

Text sources, each evaluated separately and by difficulty (clean / medium / hard):
- "perfect text (no OCR)": the printed medicine lines (all 1000 prescriptions); the ceiling
  of the matching + alert logic;
- each OCR engine with saved output in data/prescriptions/ocr/<engine>/ (the 100-image
  benchmark), plus perfect text on the same 100 pages for a like-for-like comparison.

Alert policies (config/rx_alerts.json; nothing here is tuned on these pages):
  before   every partner in the index (Phase 4 score >= 0.9, brand extensions) plus the
           known-confusion pairs: the policy before the team's 2026-10-18 decision;
  after    "known confusion" (verified Indian ground truth + ISMP pairs, always shown) plus
           "possible confusion" (model; Critical tier only, at most 2 per medicine).

Metrics
- brand match: share of printed medicines whose stem (and stem + variant) is matched.
- known-pair alert recall: share of expected alerts (a printed brand from a published Indian
  LASA pair) where the partner is shown.
    model only     without the known-confusion list: the fair test of the model;
    with list      what the app shows. The synthetic pages were generated from that same
                   list, so this measures *lookup* (matching the printed brand and finding
                   its listed partner), not discovery of new confusions.
- known-pair alert precision: of the published Indian-pair alerts raised, the share expected
  on that page (wrong ones come from OCR misreads matched to another listed brand).
- alert burden, before and after: partner alerts per page, and the share of pages *without*
  a known LASA brand from the Indian ground truth that still get any alert (a partner alert
  or a same-name warning). Those pages hold only brands outside the Indian lists, so these
  alerts are not necessarily false (ISMP pairs and unlisted look-alikes can be real); this is
  an upper bound on false alarms, not a false-alarm rate.
- disambiguation: on the 120 pages with a strength/form clue, the written brand should be
  judged more likely. Each case is also scored *swapped* (as if the partner had been printed
  with the same clue; the partner should be judged more likely). Outcomes per case: correct /
  flagged uncertain (likelihood exactly 0.5, shown as "Uncertain: both are possible") / wrong.
  A checker that always trusts the printed name gets 50% correct. Weights are fixed in
  dawasafe.rx.alerts and were not tuned on these cases.

Synthetic results only; real prescriptions are reported separately (Phase 6).

Output: results/phase5_rx_metrics.csv, results/phase5_rx_metrics.md, results/phase5_rx_per_page.csv
Run:    python scripts/phase5_rx_eval.py [--out results/phase5_v2] [--app-rules]
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from dawasafe.models.pairdata import unit_of
from dawasafe.rx.alerts import KNOWN, context_likelihood, load_alert_index, verdict_label
from dawasafe.rx.match import BrandMatcher
from dawasafe.rx.pipeline import check_prescription
from dawasafe.utils import paths

SYN = paths.DATA / "prescriptions" / "synthetic"
OCR_DIR = paths.DATA / "prescriptions" / "ocr"
ENGINES = ["tesseract", "easyocr", "paddleocr"]
COMPOSITIONS = False     # --app-rules: the app's rules (2026-10-25: composition lines, list markers,
                         # short brand names), only to check they make nothing worse; not reported
PERFECT = "perfect text (no OCR)"
OUTCOMES = ("correct", "uncertain", "wrong")


def _shown(rep, stem, punit) -> bool:
    """Is the partner unit shown for the printed brand ``stem``? Different-stem partners match on
    the stem (model partners are scored at stem level); same-stem (extension) partners on stem + variant."""
    for r in rep.medicines:
        if r.medicine.stem == stem:
            for p in r.partners:
                if p.stem == punit[0] and (punit[0] != stem or p.variant == punit[1]):
                    return True
    return False


def expected_partner(index, printed: dict, pair_id: str, partner_name: str) -> tuple[str, str] | None:
    """Partner unit (stem, variant) of an expected alert, from the known-pair index entry for that pair.

    None for a generator self-reference: for a pair inside one brand (Aamin / Aamin-A) the label
    lists both sides as partners, including the printed unit itself, which cannot be its own
    partner. A pair whose two sides are the same unit (P03 AC-2 / Ac2) is kept (same-name case).
    """
    me = (printed["stem"], printed["variant"])
    cands = [(ps, pv) for _, ps, pv, pid in index.known.get(printed["stem"], []) if pid == pair_id]
    guess = unit_of(partner_name)
    other = [c for c in cands if c != me]
    if guess == me and other:
        return None
    if guess in cands:
        return guess
    return (other or cands or [guess])[0]


def evaluate_page(label: dict, segments: list[dict], matcher: BrandMatcher, index) -> dict:
    """All per-page counts for one text source."""
    meds = label["medicines"]
    kw = {"compositions": COMPOSITIONS}
    reps = {"before": check_prescription(segments, matcher, index, use_known=True, policy="all", **kw),
            "after": check_prescription(segments, matcher, index, use_known=True, policy="tiered", **kw),
            "model_before": check_prescription(segments, matcher, index, use_known=False, policy="all", **kw),
            "model_after": check_prescription(segments, matcher, index, use_known=False, policy="tiered", **kw)}
    rep = reps["after"]
    stems = {r.medicine.stem for r in rep.medicines}
    units = {(r.medicine.stem, r.medicine.variant) for r in rep.medicines}
    row = {"n_medicines": len(meds), "brand_hits": sum(m["stem"] in stems for m in meds),
           "unit_hits": sum((m["stem"], m["variant"]) in units for m in meds),
           "expected_alerts_label": len(label["expected_alerts"]),
           "same_name_warnings": sum(r.same_name_warning for r in rep.medicines)}

    expected, seen, n_self = set(), set(), 0
    hits = dict.fromkeys(reps, 0)
    for a in label["expected_alerts"]:
        printed = next(m for m in meds if m["product_name"] == a["brand"])
        bstem = printed["stem"]
        punit = expected_partner(index, printed, a["pair_id"], a["partner"])
        if punit is None or (bstem, punit) in seen:
            n_self += punit is None
            continue
        seen.add((bstem, punit))
        expected.add((bstem, punit[0]))
        for k, r in reps.items():
            if punit == (bstem, printed["variant"]):   # one brand name for both (P03 AC-2 / Ac2): same-name warning
                hits[k] += any(x.same_name_warning for x in r.medicines if x.medicine.stem == bstem)
            else:
                hits[k] += _shown(r, bstem, punit)
    row.update({f"alert_hits_{k}": v for k, v in hits.items()})
    row["expected_alerts"], row["expected_self_refs_skipped"] = len(seen), n_self

    raised = {(r.medicine.stem, p.stem) for r in rep.medicines for p in r.partners
              if p.alert_type == KNOWN and p.kind != "published LASA pair (ISMP)"}
    row["gt_alerts_raised"], row["gt_alerts_correct"] = len(raised), len(raised & expected)
    for k in ("before", "after"):
        r = reps[k]
        row[f"alerts_{k}"] = sum(len(x.partners) for x in r.medicines)
        row[f"flagged_{k}"] = len(r.flagged)
        row[f"any_alert_{k}"] = bool(r.flagged)
    row["known_alerts_after"] = sum(p.alert_type == KNOWN for x in rep.medicines for p in x.partners)
    row["possible_alerts_after"] = row["alerts_after"] - row["known_alerts_after"]

    d = label.get("disambiguation")
    if d:
        printed = next(m for m in meds if m["product_name"] == d["written_brand"])
        wstem = printed["stem"]
        pid = next((a["pair_id"] for a in label["expected_alerts"] if a["brand"] == d["written_brand"]), None)
        pstem = (expected_partner(index, printed, pid, d["partner"]) or unit_of(d["partner"]))[0]
        r = next((x for x in rep.medicines if x.medicine.stem == wstem), None)
        row.update(disamb_case=True, disamb_clue=d["clue"], disamb_read=r is not None)
        if r is None:      # brand not read: both directions count as wrong
            row["disamb_written"] = row["disamb_swapped"] = "wrong"
        else:
            co = [x.therapeutic_class for x in rep.medicines if x is not r]
            w, p = index.stem_info(wstem), index.stem_info(pstem)
            lw, _ = context_likelihood(w, p, r.medicine.strength, r.medicine.form, co)
            ls, _ = context_likelihood(p, w, r.medicine.strength, r.medicine.form, co)
            vw, vs = verdict_label(lw), verdict_label(ls)
            row["disamb_written"] = {"written": "correct", "uncertain": "uncertain"}.get(vw, "wrong")
            row["disamb_swapped"] = {"partner": "correct", "uncertain": "uncertain"}.get(vs, "wrong")
            row["disamb_lik_written"], row["disamb_lik_swapped"] = lw, ls
    return row


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    def agg(g):
        none = g[g.expected_alerts_label == 0]
        dis = g[g["disamb_case"].fillna(False).astype(bool)] if "disamb_case" in g else g.iloc[:0]
        ne = max(g.expected_alerts.sum(), 1)
        s = {"pages": len(g), "pages_without_gt_lasa": len(none),
             "brand_match": g.brand_hits.sum() / g.n_medicines.sum(),
             "unit_match": g.unit_hits.sum() / g.n_medicines.sum(),
             "expected_alerts": int(g.expected_alerts.sum()),
             "expected_self_refs_skipped": int(g.expected_self_refs_skipped.sum()),
             "recall_model_before": g.alert_hits_model_before.sum() / ne,
             "recall_model_after": g.alert_hits_model_after.sum() / ne,
             "recall_list_before": g.alert_hits_before.sum() / ne,
             "recall_list_after": g.alert_hits_after.sum() / ne,
             "gt_alert_precision": (g.gt_alerts_correct.sum() / g.gt_alerts_raised.sum()
                                    if g.gt_alerts_raised.sum() else np.nan)}
        for k in ("before", "after"):
            s[f"alerts_per_page_{k}"] = g[f"alerts_{k}"].mean()
            s[f"flagged_meds_per_page_{k}"] = g[f"flagged_{k}"].mean()
            s[f"no_gt_pages_any_alert_{k}"] = none[f"any_alert_{k}"].mean() if len(none) else np.nan
        s["known_alerts_per_page_after"] = g.known_alerts_after.mean()
        s["possible_alerts_per_page_after"] = g.possible_alerts_after.mean()
        s["disamb_cases"] = len(dis)
        for side in ("written", "swapped"):
            for o in OUTCOMES:
                s[f"disamb_{side}_{o}"] = (dis[f"disamb_{side}"] == o).mean() if len(dis) else np.nan
        for o in OUTCOMES:
            s[f"disamb_{o}"] = ((dis.disamb_written == o).sum() + (dis.disamb_swapped == o).sum()) / (2 * len(dis)) \
                if len(dis) else np.nan
        return pd.Series(s)
    by = df.groupby(["source", "difficulty"]).apply(agg, include_groups=False).reset_index()
    tot = df.groupby("source").apply(agg, include_groups=False).reset_index().assign(difficulty="all")
    return pd.concat([by, tot]).sort_values(["source", "difficulty"]).reset_index(drop=True)


def main(out=None) -> None:
    out = out or paths.RESULTS
    stems = pd.read_parquet(paths.PROCESSED / "stems.parquet", columns=["stem"])["stem"].astype(str).tolist()
    index = load_alert_index(paths.PROCESSED)
    matcher = BrandMatcher(stems, index.unit_suffixes(), index.stem_ingredients() if COMPOSITIONS else None,
                           app_rules=COMPOSITIONS)
    ids = sorted(pd.read_csv(SYN / "manifest.csv").rx_id)
    bench = set((OCR_DIR / "benchmark_ids.txt").read_text(encoding="utf-8").split())
    rows = []
    for rid in ids:
        label = json.loads((SYN / f"{rid}.json").read_text(encoding="utf-8"))
        base = {"rx_id": rid, "difficulty": label["difficulty"], "content": label["content"], "benchmark": rid in bench}
        perfect = [{"text": m["line_text"]} for m in label["medicines"]]
        rows.append({"source": PERFECT, **base, **evaluate_page(label, perfect, matcher, index)})
        for eng in ENGINES:
            f = OCR_DIR / eng / f"{rid}.json"
            if f.exists():
                segs = json.loads(f.read_text(encoding="utf-8"))["segments"]
                rows.append({"source": eng, **base, **evaluate_page(label, segs, matcher, index)})
    df = pd.DataFrame(rows)
    df.to_csv(out / "phase5_rx_per_page.csv", index=False)
    sub = df[(df.source == PERFECT) & df.benchmark].assign(source=PERFECT + ", benchmark 100")
    res = summarise(pd.concat([df, sub], ignore_index=True))
    res.to_csv(out / "phase5_rx_metrics.csv", index=False)

    cfg = index.cfg
    lines = ["# Phase 5c: prescription checker on synthetic prescriptions", "",
             "Generated by `scripts/phase5_rx_eval.py`. Synthetic printed prescriptions only (real prescriptions "
             "are reported separately in Phase 6). Strip check not included. Metric definitions are in the "
             "script docstring.", "",
             f"Alert policy *after* (config/rx_alerts.json): known confusions always shown; possible confusions "
             f"= model score >= {cfg['model_alert_min']} (or brand extension), tier in {cfg['possible_tiers']}, "
             f"at most {cfg['max_possible_per_medicine']} per medicine. *Before*: every index partner. Not tuned on "
             f"these pages; the final app cutoff will be set from the Phase 6 pharmacist ratings.", "",
             "Pages per source: " + ", ".join(f"{s}: {int(n)}" for s, n in
                                             res[res.difficulty == "all"][["source", "pages"]].itertuples(index=False)),
             ""]

    def table(col, title, note=""):
        p = res.pivot(index="source", columns="difficulty", values=col)
        return [f"## {title}", ""] + ([note, ""] if note else []) + \
            [p[[c for c in ("clean", "medium", "hard", "all") if c in p]].round(3).to_markdown(), ""]

    lines += table("brand_match", "Brand match (stem)")
    lines += table("unit_match", "Brand match (stem + variant)")
    lines += table("recall_model_before", "Known-pair alert recall, model only, before (all index partners)")
    lines += table("recall_model_after", "Known-pair alert recall, model only, after (Critical, max 2)")
    lines += table("recall_list_after", "Known-pair alert recall with the known-confusion list (after)",
                   "Lookup, not discovery: the synthetic pages were generated from this same list, so this measures "
                   "whether the printed brand is read and its listed partner found.")
    lines += table("gt_alert_precision", "Indian known-pair alert precision")
    lines += table("alerts_per_page_before", "Partner alerts per page, before")
    lines += table("alerts_per_page_after", "Partner alerts per page, after")
    lines += table("no_gt_pages_any_alert_before", "Pages without a known Indian LASA brand that get any alert, before",
                   "Upper bound on false alarms: these pages may still hold real (ISMP or unlisted) look-alikes.")
    lines += table("no_gt_pages_any_alert_after", "Pages without a known Indian LASA brand that get any alert, after")
    lines += table("disamb_correct", "Disambiguation: correct (written + swapped; always-trust-printed = 0.5)")
    lines += table("disamb_uncertain", "Disambiguation: flagged uncertain (shown as 'Uncertain: both are possible')")
    lines += table("disamb_wrong", "Disambiguation: wrong")
    (out / "phase5_rx_metrics.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    import sys
    from pathlib import Path
    # --out DIR: write the result files there instead of results/ (used for the version 2 line-rule re-run,
    # results/phase5_v2/; results/phase5_* stay the reported version 1 results)
    # --app-rules: the app's matching rules (BrandMatcher(app_rules=True), compositions=True; 2026-10-25),
    # only to confirm on the synthetic pages that they make nothing worse; use with --out
    COMPOSITIONS = "--app-rules" in sys.argv
    if COMPOSITIONS and "--out" not in sys.argv:
        sys.exit("--app-rules needs --out (results/phase5_* and results/phase5_v2/ stay as reported)")
    main(Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else None)
