"""Phase 5b: PaddleOCR on the benchmark images. Standalone: runs in the separate Python 3.12
environment (.venv-paddle), because PaddlePaddle has no Python 3.14 build.

CPU settings: PP-OCRv5 mobile detection/recognition models (the default medium models took
~80 s per image on this laptop), MKL-DNN off (PaddlePaddle 3.3 oneDNN error on this CPU).
Output format is the same as scripts/phase5_ocr_run.py.

Run:  .venv-paddle/Scripts/python scripts/phase5_ocr_paddle.py [--limit N]
      --limit N: process at most N not-yet-done images, then exit (to bound memory on a low-RAM
      laptop, call it repeatedly; done images are skipped). Images are processed one at a time.
      .venv-paddle/Scripts/python scripts/phase5_ocr_paddle.py --image IN.jpg --out OUT.json
      single-image mode, used by the Streamlit app (dawasafe.rx.ocr.PaddleSubprocessEngine).
      .venv-paddle/Scripts/python scripts/phase5_ocr_paddle.py --dir IN_DIR --outdir OUT_DIR [--limit N]
      folder mode (real prescriptions, scripts/real_rx_eval.py): every *.jpg / *.jpeg in IN_DIR -> OUT_DIR/<name>.json.
"""
import gc
import json
import sys
import time
from pathlib import Path

from paddleocr import PaddleOCR

ROOT = Path(__file__).resolve().parents[1]
SYN = ROOT / "data" / "prescriptions" / "synthetic"
OCR_DIR = ROOT / "data" / "prescriptions" / "ocr"


def make_ocr() -> PaddleOCR:
    return PaddleOCR(use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=False,
                     lang="en", device="cpu", enable_mkldnn=False,
                     text_detection_model_name="PP-OCRv5_mobile_det",
                     text_recognition_model_name="en_PP-OCRv5_mobile_rec")


def read_image(ocr: PaddleOCR, path: Path) -> dict:
    """{'segments': [{'text', 'box', 'conf'}], 'seconds': float} for one image."""
    t = time.time()
    r = ocr.predict(str(path))[0]
    segs = []
    for text, poly, conf in zip(r["rec_texts"], r["rec_polys"], r["rec_scores"]):
        xs, ys = [float(p[0]) for p in poly], [float(p[1]) for p in poly]
        segs.append({"text": text, "box": [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))],
                     "conf": float(conf)})
    return {"segments": segs, "seconds": time.time() - t}


def main(limit: int | None = None, src: Path = SYN, out: Path = OCR_DIR / "paddleocr", ids: list[str] | None = None):
    if ids is None:
        ids = (OCR_DIR / "benchmark_ids.txt").read_text(encoding="utf-8").split()
    ocr = make_ocr()
    out.mkdir(parents=True, exist_ok=True)
    todo = [rid for rid in ids if not (out / f"{rid}.json").exists()]
    for k, rid in enumerate(todo[:limit] if limit else todo, start=1):
        img = src / f"{rid}.jpg"
        if not img.exists():                      # the fresh real set (real_v2) is saved as .jpeg
            img = img.with_suffix(".jpeg")
        res = read_image(ocr, img)
        (out / f"{rid}.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
        del res
        gc.collect()
        print(f"paddleocr: {rid} done ({len(ids) - len(todo) + k}/{len(ids)})", flush=True)


if __name__ == "__main__":
    if "--image" in sys.argv:
        src, dst = Path(sys.argv[sys.argv.index("--image") + 1]), Path(sys.argv[sys.argv.index("--out") + 1])
        dst.write_text(json.dumps(read_image(make_ocr(), src), ensure_ascii=False), encoding="utf-8")
    else:
        lim = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
        if "--dir" in sys.argv:
            src = Path(sys.argv[sys.argv.index("--dir") + 1])
            main(lim, src, Path(sys.argv[sys.argv.index("--outdir") + 1]), sorted(p.stem for p in src.iterdir() if p.suffix.lower() in (".jpg", ".jpeg")))
        else:
            main(lim)
