"""Phase 5b: PaddleOCR on the benchmark images. Standalone: runs in the separate Python 3.12
environment (.venv-paddle), because PaddlePaddle has no Python 3.14 build.

CPU settings: PP-OCRv5 mobile detection/recognition models (the default medium models took
~80 s per image on this laptop), MKL-DNN off (PaddlePaddle 3.3 oneDNN error on this CPU).
Output format is the same as scripts/phase5_ocr_run.py.

Run:  .venv-paddle/Scripts/python scripts/phase5_ocr_paddle.py
"""
import json
import time
from pathlib import Path

from paddleocr import PaddleOCR

ROOT = Path(__file__).resolve().parents[1]
SYN = ROOT / "data" / "prescriptions" / "synthetic"
OCR_DIR = ROOT / "data" / "prescriptions" / "ocr"


def main():
    ids = (OCR_DIR / "benchmark_ids.txt").read_text(encoding="utf-8").split()
    ocr = PaddleOCR(use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=False,
                    lang="en", device="cpu", enable_mkldnn=False,
                    text_detection_model_name="PP-OCRv5_mobile_det",
                    text_recognition_model_name="en_PP-OCRv5_mobile_rec")
    out = OCR_DIR / "paddleocr"
    out.mkdir(parents=True, exist_ok=True)
    for k, rid in enumerate(ids, start=1):
        f = out / f"{rid}.json"
        if f.exists():
            continue
        t = time.time()
        r = ocr.predict(str(SYN / f"{rid}.jpg"))[0]
        segs = []
        for text, poly, conf in zip(r["rec_texts"], r["rec_polys"], r["rec_scores"]):
            xs, ys = [float(p[0]) for p in poly], [float(p[1]) for p in poly]
            segs.append({"text": text, "box": [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))],
                         "conf": float(conf)})
        f.write_text(json.dumps({"segments": segs, "seconds": time.time() - t}, ensure_ascii=False), encoding="utf-8")
        if k % 10 == 0:
            print(f"paddleocr: {k}/{len(ids)}", flush=True)


if __name__ == "__main__":
    main()
