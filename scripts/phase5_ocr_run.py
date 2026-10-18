"""Phase 5b: run one OCR engine on the 100-image benchmark (or on all images).

Benchmark: 100 synthetic prescriptions, stratified by difficulty (34 clean, 33 medium, 33 hard;
seed 42), listed in data/prescriptions/ocr/benchmark_ids.txt (created on first run).
Output: data/prescriptions/ocr/<engine>/rx_XXXX.json  {"segments": [...], "seconds": float}

EasyOCR and Tesseract run here; PaddleOCR runs in its own Python 3.12 environment
(scripts/phase5_ocr_paddle.py) and writes the same format.

Run:  python scripts/phase5_ocr_run.py --engine easyocr|tesseract [--all]
"""
from __future__ import annotations

import json
import sys
import time

import pandas as pd

from dawasafe.rx.ocr import ENGINES
from dawasafe.utils import paths

SEED = 42
SYN = paths.DATA / "prescriptions" / "synthetic"
OCR_DIR = paths.DATA / "prescriptions" / "ocr"
PER_DIFFICULTY = {"clean": 34, "medium": 33, "hard": 33}


def benchmark_ids() -> list[str]:
    f = OCR_DIR / "benchmark_ids.txt"
    if f.exists():
        return f.read_text(encoding="utf-8").split()
    man = pd.read_csv(SYN / "manifest.csv")
    ids = pd.concat([man[man.difficulty == d].sample(n, random_state=SEED) for d, n in PER_DIFFICULTY.items()])
    ids = sorted(ids.rx_id)
    OCR_DIR.mkdir(parents=True, exist_ok=True)
    f.write_text("\n".join(ids), encoding="utf-8")
    return ids


def main(engine: str, all_images: bool = False) -> None:
    ids = sorted(pd.read_csv(SYN / "manifest.csv").rx_id) if all_images else benchmark_ids()
    eng = ENGINES[engine]()
    out = OCR_DIR / engine
    out.mkdir(parents=True, exist_ok=True)
    for k, rid in enumerate(ids, start=1):
        f = out / f"{rid}.json"
        if f.exists():
            continue
        t = time.time()
        segs = eng.read(SYN / f"{rid}.jpg")
        f.write_text(json.dumps({"segments": segs, "seconds": time.time() - t}, ensure_ascii=False), encoding="utf-8")
        if k % 10 == 0:
            print(f"{engine}: {k}/{len(ids)}", flush=True)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--engine") + 1], "--all" in sys.argv)
