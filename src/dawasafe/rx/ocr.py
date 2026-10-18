"""OCR engine wrappers (Phase 5b). Every engine returns the same format:

    [{"text": str, "box": [x0, y0, x1, y1], "conf": float}, ...]   one entry per text segment

EasyOCR and Tesseract run in the main environment. PaddleOCR has no build for
Python 3.14, so it runs in a separate Python 3.12 environment
(scripts/phase5_ocr_paddle.py, standalone) and writes the same JSON format.
"""
from __future__ import annotations

import os
import shutil

TESSERACT_DEFAULT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


class EasyOCREngine:
    name = "easyocr"

    def __init__(self):
        import easyocr
        self.reader = easyocr.Reader(["en"], gpu=False, verbose=False)

    def read(self, path: str) -> list[dict]:
        out = []
        for box, text, conf in self.reader.readtext(str(path)):
            xs, ys = [p[0] for p in box], [p[1] for p in box]
            out.append({"text": text, "box": [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))],
                        "conf": float(conf)})
        return out


class TesseractEngine:
    """Tesseract via pytesseract; words are grouped into Tesseract's own text lines."""
    name = "tesseract"

    def __init__(self, psm: int = 3):
        import pytesseract
        if not shutil.which("tesseract") and os.path.exists(TESSERACT_DEFAULT):
            pytesseract.pytesseract.tesseract_cmd = TESSERACT_DEFAULT
        self.pt, self.config = pytesseract, f"--psm {psm}"

    def read(self, path: str) -> list[dict]:
        d = self.pt.image_to_data(str(path), config=self.config, output_type=self.pt.Output.DICT)
        lines = {}
        for i, word in enumerate(d["text"]):
            if not word.strip():
                continue
            key = (d["block_num"][i], d["par_num"][i], d["line_num"][i])
            x, y, w, h = d["left"][i], d["top"][i], d["width"][i], d["height"][i]
            e = lines.setdefault(key, {"words": [], "box": [x, y, x + w, y + h], "conf": []})
            e["words"].append(word)
            e["box"] = [min(e["box"][0], x), min(e["box"][1], y), max(e["box"][2], x + w), max(e["box"][3], y + h)]
            e["conf"].append(float(d["conf"][i]))
        return [{"text": " ".join(e["words"]), "box": e["box"], "conf": sum(e["conf"]) / len(e["conf"]) / 100}
                for e in lines.values()]


ENGINES = {"easyocr": EasyOCREngine, "tesseract": TesseractEngine}
