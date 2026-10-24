"""Phase 5b: compare OCR engines on the 100-image benchmark.

Metrics, per engine and difficulty (clean / medium / hard):
- character accuracy on medicine lines: for each printed medicine line, the best-aligned
  substring of any OCR segment (rapidfuzz partial alignment); accuracy = 1 - edit distance /
  length of the printed line (floored at 0). Case-insensitive.
- brand-match accuracy: share of printed medicines whose catalogue stem is found on that page,
  pooled over all medicines of a difficulty level; "unit" also requires the variant (Pan vs Pan-D).
  Matching is the prescription checker's own (matcher with brand-unit suffixes, then
  ``AlertIndex.resolve_variant``), so these figures equal the brand-match tables of
  results/phase5_rx_metrics.md (revision 2026-10-21; before, the bare matcher and a per-page
  mean were used, e.g. PaddleOCR hard 0.970 instead of 0.980).
- extra matches per page: matched stems that are not on the page (false brand matches).
- seconds per image (CPU, this laptop; one engine at a time).
"perfect text" runs the matcher on the printed lines themselves (no OCR): the matcher's ceiling.

Input:  data/prescriptions/ocr/<engine>/rx_XXXX.json, data/prescriptions/synthetic/rx_XXXX.json
Output: results/phase5_ocr_comparison.csv, results/phase5_ocr_comparison.md

Run:  python scripts/phase5_ocr_eval.py [--out results/phase5_v2] [--app-rules]
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

from dawasafe.rx.alerts import load_alert_index
from dawasafe.rx.match import BrandMatcher
from dawasafe.utils import paths

SYN = paths.DATA / "prescriptions" / "synthetic"
OCR_DIR = paths.DATA / "prescriptions" / "ocr"
ENGINES = ["tesseract", "easyocr", "paddleocr"]
COMPOSITIONS = False     # --app-rules: the app's rules (2026-10-25: composition lines, list markers,
                         # short brand names), only to check they make nothing worse; not reported


def char_accuracy(truth: str, segments: list[str]) -> float:
    """1 - edit distance between the printed line and its best-aligned OCR substring."""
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


def evaluate_page(label: dict, segments: list[dict], matcher: BrandMatcher, index=None) -> dict:
    meds = label["medicines"]
    texts = [s["text"] for s in segments]
    found = matcher.match_segments(segments, compositions=COMPOSITIONS)
    if index is not None:                    # printed suffix -> catalogue unit, as in the checker
        for m in found:
            m.variant, _ = index.resolve_variant(m.stem, m.variant)
    stems = {m.stem for m in found}
    units = {(m.stem, m.variant) for m in found}
    truth_stems = {m["stem"] for m in meds}
    return {"char_acc": float(np.mean([char_accuracy(m["line_text"], texts) for m in meds])),
            "brand_hits": sum(m["stem"] in stems for m in meds),
            "unit_hits": sum((m["stem"], m["variant"]) in units for m in meds),
            "extra_matches": len(stems - truth_stems), "n_medicines": len(meds)}


def main(out=None) -> None:
    out = out or paths.RESULTS
    ids = (OCR_DIR / "benchmark_ids.txt").read_text(encoding="utf-8").split()
    stems = pd.read_parquet(paths.PROCESSED / "stems.parquet", columns=["stem"])["stem"].astype(str).tolist()
    index = load_alert_index(paths.PROCESSED)
    matcher = BrandMatcher(stems, index.unit_suffixes(), index.stem_ingredients() if COMPOSITIONS else None,
                           app_rules=COMPOSITIONS)
    rows = []
    for rid in ids:
        label = json.loads((SYN / f"{rid}.json").read_text(encoding="utf-8"))
        perfect = [{"text": m["line_text"]} for m in label["medicines"]]
        r = evaluate_page(label, perfect, matcher, index)
        rows.append({"engine": "perfect text (no OCR)", "rx_id": rid, "difficulty": label["difficulty"], **r,
                     "seconds": 0.0})
        for eng in ENGINES:
            f = OCR_DIR / eng / f"{rid}.json"
            if not f.exists():
                continue
            o = json.loads(f.read_text(encoding="utf-8"))
            rows.append({"engine": eng, "rx_id": rid, "difficulty": label["difficulty"],
                         **evaluate_page(label, o["segments"], matcher, index), "seconds": o["seconds"]})
    df = pd.DataFrame(rows)
    df.to_csv(out / "phase5_ocr_per_image.csv", index=False)
    agg = {"images": ("rx_id", "count"), "char_acc": ("char_acc", "mean"), "brand_hits": ("brand_hits", "sum"),
           "unit_hits": ("unit_hits", "sum"), "n_medicines": ("n_medicines", "sum"),
           "extra_matches_per_page": ("extra_matches", "mean"), "sec_per_image": ("seconds", "mean")}
    by = df.groupby(["engine", "difficulty"]).agg(**agg).reset_index()
    tot = df.groupby("engine").agg(**agg).reset_index().assign(difficulty="all")
    res = pd.concat([by, tot]).sort_values(["engine", "difficulty"])
    res["brand_acc"] = res.brand_hits / res.n_medicines
    res["unit_acc"] = res.unit_hits / res.n_medicines
    res = res[["engine", "difficulty", "images", "char_acc", "brand_acc", "unit_acc", "extra_matches_per_page",
               "sec_per_image"]]
    res.to_csv(out / "phase5_ocr_comparison.csv", index=False)

    def pivot(col):
        return res.pivot(index="engine", columns="difficulty", values=col)[["clean", "medium", "hard", "all"]].round(3)

    missing = [e for e in ENGINES if e not in set(df.engine)]
    lines = ["# Phase 5b: OCR engine comparison (synthetic printed prescriptions)", "",
             "Generated by `scripts/phase5_ocr_eval.py` on the same 100 synthetic images (34 clean, 33 medium, "
             "33 hard; `data/prescriptions/ocr/benchmark_ids.txt`). CPU only, one engine at a time. "
             "Synthetic results only; real prescriptions are reported separately (Phase 6).", "",
             "Engines: Tesseract 5.4 (pytesseract, page segmentation mode 3); EasyOCR 1.7.2 (English, CPU); "
             "PaddleOCR 3.7 with PP-OCRv5 mobile models (separate Python 3.12 environment, since PaddlePaddle has "
             "no Python 3.14 build; MKL-DNN off).", ""]
    if missing:
        lines += [f"**Not run:** {', '.join(missing)}.", ""]
    for col, title in (("char_acc", "Character accuracy on medicine lines"),
                       ("brand_acc", "Brand-match accuracy (catalogue stem found)"),
                       ("unit_acc", "Brand-match accuracy including the variant (stem + variant)"),
                       ("extra_matches_per_page", "False brand matches per page"),
                       ("sec_per_image", "Seconds per image")):
        lines += [f"## {title}", "", pivot(col).to_markdown(), ""]
    (out / "phase5_ocr_comparison.md").write_text("\n".join(lines), encoding="utf-8")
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
