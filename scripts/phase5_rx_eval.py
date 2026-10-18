"""Phase 5c: evaluate the prescription checker (matching -> alerts -> context) on synthetic prescriptions.

Text sources, each evaluated separately and by difficulty (clean / medium / hard):
- "perfect text (no OCR)": the printed medicine lines (all 1000 prescriptions); the ceiling
  of the matching + alert logic;
- each OCR engine with saved output in data/prescriptions/ocr/<engine>/ (the 100-image
  benchmark, or all images if the engine was run with --all).

Metrics
- brand match: share of printed medicines whose stem (and stem + variant) is matched.
- known-pair alert recall: share of expected alerts (a printed brand from a published Indian
  LASA pair) where the partner is listed. Two settings:
    model only        Phase 4 partners (score >= ALERT_MIN) and brand extensions;
    model + list      also the published Indian pair list (``use_known=True``).
  "model only" is the fair test of the model; "model + list" is what the app shows.
- known-pair alert precision: of the published-pair alerts raised, the share that are
  expected on that page (wrong ones come from OCR misreads matched to another known brand).
- alert burden: flagged medicines per page, and the share of pages with a Critical/High
  partner, on pages with and without a known LASA brand. Pages "without" contain only brands
  outside the published lists, which may still have real (unlisted) look-alikes, so this is
  an upper bound on false alarms, not a false-alarm rate.
- disambiguation: on the 120 pages with a strength/form clue, the written brand should be
  judged more likely (likelihood > 0.5). Each case is also scored *swapped* (as if the
  partner had been printed with the same strength/form; expected likelihood < 0.5), so a
  checker that always trusts the printed name scores 50%. Ties (exactly 0.5) count as wrong.
  The context weights are fixed in dawasafe.rx.alerts and were not tuned on these cases.

Synthetic results only; real prescriptions are reported separately (Phase 6).

Output: results/phase5_rx_metrics.csv, results/phase5_rx_metrics.md, results/phase5_rx_per_page.csv
Run:    python scripts/phase5_rx_eval.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from dawasafe.models.pairdata import unit_of
from dawasafe.rx.alerts import context_likelihood, load_alert_index
from dawasafe.rx.match import BrandMatcher
from dawasafe.rx.pipeline import check_prescription
from dawasafe.utils import paths

SYN = paths.DATA / "prescriptions" / "synthetic"
OCR_DIR = paths.DATA / "prescriptions" / "ocr"
ENGINES = ["tesseract", "easyocr", "paddleocr"]
PERFECT = "perfect text (no OCR)"
SERIOUS = {"Critical", "High"}


def evaluate_page(label: dict, segments: list[dict], matcher: BrandMatcher, index) -> dict:
    """All per-page counts for one text source."""
    meds = label["medicines"]
    rep_m = check_prescription(segments, matcher, index, use_known=False)
    rep_k = check_prescription(segments, matcher, index, use_known=True)
    stems = {r.medicine.stem for r in rep_m.medicines}
    units = {(r.medicine.stem, r.medicine.variant) for r in rep_m.medicines}

    def partners_of(rep, stem):
        return {p.stem for r in rep.medicines if r.medicine.stem == stem for p in r.partners}

    exp, hit_m, hit_k = 0, 0, 0
    expected_known = set()
    for a in label["expected_alerts"]:
        bstem = next(m["stem"] for m in meds if m["product_name"] == a["brand"])
        pstem = next((ps for ps, pid in index.known.get(bstem, []) if pid == a["pair_id"]), unit_of(a["partner"])[0])
        expected_known.add((bstem, pstem))
        exp += 1
        if pstem == bstem:     # both names normalize to one brand (P03 AC-2 / Ac2): a same-name warning
            ok = any(r.same_name_warning for r in rep_m.medicines if r.medicine.stem == bstem)
            hit_m, hit_k = hit_m + ok, hit_k + ok
            continue
        hit_m += pstem in partners_of(rep_m, bstem)
        hit_k += pstem in partners_of(rep_k, bstem)
    raised_known = {(r.medicine.stem, p.stem) for r in rep_k.medicines for p in r.partners
                    if p.kind.startswith("published")}
    row = {"n_medicines": len(meds), "brand_hits": sum(m["stem"] in stems for m in meds),
           "unit_hits": sum((m["stem"], m["variant"]) in units for m in meds),
           "expected_alerts": exp, "alert_hits_model": hit_m, "alert_hits_list": hit_k,
           "known_alerts_raised": len(raised_known), "known_alerts_correct": len(raised_known & expected_known),
           "flagged_medicines": len(rep_m.flagged),
           "serious_page": any(p.tier in SERIOUS for r in rep_m.medicines for p in r.partners),
           "same_name_warnings": sum(r.same_name_warning for r in rep_m.medicines)}

    d = label.get("disambiguation")
    if d:
        wstem = next(m["stem"] for m in meds if m["product_name"] == d["written_brand"])
        pid = next((a["pair_id"] for a in label["expected_alerts"] if a["brand"] == d["written_brand"]), None)
        pstem = next((ps for ps, p in index.known.get(wstem, []) if p == pid), unit_of(d["partner"])[0])
        r = next((r for r in rep_m.medicines if r.medicine.stem == wstem), None)
        row["disamb_case"] = True
        row["disamb_clue"] = d["clue"]
        if r is None:
            row["disamb_written_ok"] = row["disamb_swapped_ok"] = False
            row["disamb_read"] = False
        else:
            co = [x.therapeutic_class for x in rep_m.medicines if x is not r]
            w, p = index.stem_info(wstem), index.stem_info(pstem)
            lw, _ = context_likelihood(w, p, r.medicine.strength, r.medicine.form, co)
            ls, _ = context_likelihood(p, w, r.medicine.strength, r.medicine.form, co)
            row.update(disamb_read=True, disamb_written_ok=lw > 0.5, disamb_swapped_ok=ls < 0.5,
                       disamb_lik_written=lw, disamb_lik_swapped=ls)
    return row


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    def agg(g):
        lasa, none = g[g.expected_alerts > 0], g[g.expected_alerts == 0]
        dis = g[g.get("disamb_case", pd.Series(False, index=g.index)).fillna(False).astype(bool)]
        n_dis = len(dis)
        ok = (dis.disamb_written_ok.astype(bool).sum() + dis.disamb_swapped_ok.astype(bool).sum()) if n_dis else 0
        kr = g.known_alerts_raised.sum()
        return pd.Series({
            "pages": len(g),
            "brand_match": g.brand_hits.sum() / g.n_medicines.sum(),
            "unit_match": g.unit_hits.sum() / g.n_medicines.sum(),
            "expected_alerts": int(g.expected_alerts.sum()),
            "alert_recall_model": g.alert_hits_model.sum() / max(g.expected_alerts.sum(), 1),
            "alert_recall_model_list": g.alert_hits_list.sum() / max(g.expected_alerts.sum(), 1),
            "known_alert_precision": g.known_alerts_correct.sum() / kr if kr else np.nan,
            "flagged_per_page_lasa": lasa.flagged_medicines.mean() if len(lasa) else np.nan,
            "flagged_per_page_none": none.flagged_medicines.mean() if len(none) else np.nan,
            "serious_pages_lasa": lasa.serious_page.mean() if len(lasa) else np.nan,
            "serious_pages_none": none.serious_page.mean() if len(none) else np.nan,
            "disamb_cases": n_dis,
            "disamb_accuracy": ok / (2 * n_dis) if n_dis else np.nan,
            "disamb_written_acc": dis.disamb_written_ok.astype(bool).mean() if n_dis else np.nan,
            "disamb_swapped_acc": dis.disamb_swapped_ok.astype(bool).mean() if n_dis else np.nan,
        })
    by = df.groupby(["source", "difficulty"]).apply(agg, include_groups=False).reset_index()
    tot = df.groupby("source").apply(agg, include_groups=False).reset_index().assign(difficulty="all")
    return pd.concat([by, tot]).sort_values(["source", "difficulty"]).reset_index(drop=True)


def main() -> None:
    stems = pd.read_parquet(paths.PROCESSED / "stems.parquet", columns=["stem"])["stem"].astype(str).tolist()
    matcher = BrandMatcher(stems)
    index = load_alert_index(paths.PROCESSED)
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
    df.to_csv(paths.RESULTS / "phase5_rx_per_page.csv", index=False)
    # perfect text on the benchmark subset too, so OCR engines can be compared like for like
    sub = df[(df.source == PERFECT) & df.benchmark].assign(source=PERFECT + ", benchmark 100")
    res = summarise(pd.concat([df, sub], ignore_index=True))
    res.to_csv(paths.RESULTS / "phase5_rx_metrics.csv", index=False)

    lines = ["# Phase 5c: prescription checker on synthetic prescriptions", "",
             "Generated by `scripts/phase5_rx_eval.py`. Synthetic printed prescriptions only (real prescriptions "
             "are reported separately in Phase 6). Strip check not included. Alerts use the Phase 4 audit scorer "
             "(partners with score >= 0.9, plus brand extensions with different drugs). Metric definitions are in "
             "the script docstring.", "",
             "Pages per source: " + ", ".join(f"{s}: {n}" for s, n in res[res.difficulty == 'all'][['source', 'pages']]
                                             .itertuples(index=False)), ""]
    for col, title in (("brand_match", "Brand match (stem)"), ("unit_match", "Brand match (stem + variant)"),
                       ("alert_recall_model", "Known-pair alert recall, model only"),
                       ("alert_recall_model_list", "Known-pair alert recall, model + published list"),
                       ("known_alert_precision", "Published-pair alert precision"),
                       ("flagged_per_page_lasa", "Flagged medicines per page (pages with a known LASA brand)"),
                       ("flagged_per_page_none", "Flagged medicines per page (pages without; upper bound on false alarms)"),
                       ("serious_pages_none", "Pages without a known LASA brand that show a Critical/High partner"),
                       ("disamb_accuracy", "Disambiguation accuracy (written + swapped; always-trust-printed = 0.5)")):
        p = res.pivot(index="source", columns="difficulty", values=col)
        lines += [f"## {title}", "", p[[c for c in ("clean", "medium", "hard", "all") if c in p]].round(3).to_markdown(), ""]
    (paths.RESULTS / "phase5_rx_metrics.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
