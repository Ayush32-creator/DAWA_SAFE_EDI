"""Synthetic printed prescriptions for testing the prescription pipeline (Phase 5a).

Every image is a clearly fictional document: doctor, clinic and patient details
are invented and each page carries the footer "SYNTHETIC TEST DOCUMENT - NOT A
REAL PRESCRIPTION". The medicines are real Indian brands with real strengths
from the clean A-Z table, so OCR and brand matching are tested on real names.

Content (per prescription, fixed seed)
    3-6 medicines, each with a dosing pattern (1-0-1 ...), duration and instruction.
    ~50% of prescriptions contain at least one *known LASA brand* (a brand of an
    Indian ground-truth pair whose two brands are both in A-Z); the expected
    alert is that brand with its published partner(s). The other ~50% contain
    no ground-truth brand (to measure false alarms).
    ~12% of all prescriptions are *disambiguation cases*: a known LASA brand is
    written with a strength or dosage form that exists in A-Z for that brand
    but not for its partner, so the context points to the written brand.
Layout
    6 templates (clinic letterhead, hospital OPD slip, e-prescription, pharmacy
    bill, numbered list, table), 4 font families (sans, serif, mono, narrow =
    DejaVu Sans compressed to 82% width); bundled matplotlib fonts, so images
    are identical on every machine.
Difficulty (about one third each; dawasafe.rx.degrade)
    clean, medium (tilt, mild blur, uneven light), hard (strong blur, shadow,
    fold, low resolution, noise, heavy JPEG).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from dawasafe.data.brand_parser import parse_name
from dawasafe.models.pairdata import unit_of

FONT_DIR = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
FONTS = {"sans": ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf"),
         "serif": ("DejaVuSerif.ttf", "DejaVuSerif-Bold.ttf"),
         "mono": ("DejaVuSansMono.ttf", "DejaVuSansMono-Bold.ttf"),
         "narrow": ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf")}
NARROW = 0.82
TEMPLATES = ["clinic_letterhead", "hospital_opd", "e_prescription", "pharmacy_bill", "numbered_list", "table"]
FORM_ABBR = {"tablet": "Tab.", "capsule": "Cap.", "syrup": "Syp.", "injection": "Inj.", "cream": "Cream",
             "dry syrup": "Dry Syp.", "oral suspension": "Susp.", "suspension": "Susp.", "eye drop": "Eye Drops",
             "gel": "Gel", "ointment": "Oint.", "lotion": "Lotion", "oral drops": "Drops", "drop": "Drops",
             "soft gelatin capsule": "Cap.", "solution": "Soln.", "ear drop": "Ear Drops", "nasal spray": "Nasal Spray"}
DOSING = ["1-0-1", "1-1-1", "1-0-0", "0-0-1", "0-1-0", "1-1-0", "SOS", "1-0-1 (x2)", "½-0-½"]
DURATION = ["x 3 days", "x 5 days", "x 7 days", "x 10 days", "x 2 weeks", "x 1 month", "continue"]
INSTR = ["after food", "before food", "at bedtime", "with water", "", ""]
FIRST = ["Asha", "Ravi", "Meera", "Arjun", "Kavya", "Rohan", "Nisha", "Vikram", "Sana", "Imran", "Divya", "Karan"]
LAST = ["Sample", "Testwala", "Demo", "Example", "Specimen", "Fictive"]
TOWNS = ["Testnagar", "Sampleville", "Demopur", "Exampleabad"]
FOOTER = "SYNTHETIC TEST DOCUMENT - NOT A REAL PRESCRIPTION - FICTIONAL NAMES"
PAGE = (1240, 1754)          # A5-ish at 150 dpi, portrait


# ---------------------------------------------------------------- catalogue

@dataclass
class Med:
    """One medicine line on a prescription."""
    product_name: str
    stem: str
    variant: str
    strength: str
    form: str
    text: str                  # what is printed, e.g. "Tab. Teldil R 40mg/2.5mg"
    dosing: str
    duration: str
    instruction: str
    is_known_lasa: bool = False
    gt_pairs: tuple = ()       # ground-truth pair ids this brand belongs to
    partners: tuple = ()       # published partner brand names (expected alert)


def printed_name(product_name: str, form: str) -> str:
    """Product name as printed: form word moved to the front as an abbreviation ('Tab. Olvance 20mg')."""
    name = re.sub(r"\s+", " ", product_name).strip()
    if form:
        name = re.sub(rf"\s*\b{re.escape(form)}\b", "", name, flags=re.I).strip()
    abbr = FORM_ABBR.get(form, form.title() if form else "")
    return f"{abbr} {name}".strip()


class RxCatalogue:
    """Live A-Z products to draw from, plus the known LASA pool from the Indian ground truth."""

    def __init__(self, brands: pd.DataFrame, test: pd.DataFrame, generic_stems: set[str]):
        b = brands[~brands.is_junk & ~brands.is_exact_duplicate & ~brands.is_discontinued].copy()
        for c in ("name", "stem", "variant", "strength", "form"):
            b[c] = b[c].fillna("").astype(str)
        b = b[(b.form.isin(FORM_ABBR)) & (b.stem != "") & ~b.stem.isin(generic_stems)]
        self.products = b[["name", "stem", "variant", "strength", "form"]].reset_index(drop=True)
        self.by_stem = self.products.groupby("stem").indices
        self.strengths = self.products.groupby("stem")["strength"].agg(lambda s: set(s) - {""}).to_dict()
        self.forms = self.products.groupby("stem")["form"].agg(set).to_dict()

        # known LASA pool: test pairs with both brands in A-Z; units from the matched A-Z names
        lasa = {}
        t = test[test.use_kaggle_tasks.astype(bool)]
        for r in t.itertuples(index=False):
            for s, o in (("a", "b"), ("b", "a")):
                kn = getattr(r, f"kaggle_name_{s}")
                if not isinstance(kn, str) or not kn:
                    continue
                stem = unit_of(kn)[0]
                ostem = unit_of(getattr(r, f"kaggle_name_{o}"))[0] if isinstance(getattr(r, f"kaggle_name_{o}"), str) else ""
                e = lasa.setdefault(stem, {"pairs": [], "partners": [], "partner_stems": [], "kaggle_name": kn})
                e["pairs"].append(r.pair_id)
                e["partners"].append(getattr(r, f"brand_{o}"))
                e["partner_stems"].append(ostem)
        self.lasa = {k: v for k, v in lasa.items() if k in self.by_stem}
        self.gt_stems = set(lasa) | {s for v in lasa.values() for s in v["partner_stems"]}
        self.safe_idx = np.flatnonzero(~self.products.stem.isin(self.gt_stems).to_numpy())

    def disambiguation_options(self, stem: str) -> list[tuple]:
        """(product row, clue, value, partner) where the strength/form exists for ``stem`` but not its partner."""
        e = self.lasa[stem]
        out = []
        for ps, partner in zip(e["partner_stems"], e["partners"]):
            if not ps or ps not in self.by_stem or ps == stem:
                continue
            for i in self.by_stem[stem]:
                r = self.products.iloc[i]
                if r.strength and r.strength not in self.strengths.get(ps, set()):
                    out.append((i, "strength", r.strength, partner))
                elif r.form not in self.forms.get(ps, set()):
                    out.append((i, "form", r.form, partner))
        return out


def _med(cat: RxCatalogue, i: int, rng) -> Med:
    r = cat.products.iloc[i]
    lasa = cat.lasa.get(r.stem)
    return Med(product_name=r["name"], stem=r.stem, variant=r.variant, strength=r.strength, form=r.form,
               text=printed_name(r["name"], r.form), dosing=str(rng.choice(DOSING)),
               duration=str(rng.choice(DURATION)), instruction=str(rng.choice(INSTR)),
               is_known_lasa=lasa is not None, gt_pairs=tuple(lasa["pairs"]) if lasa else (),
               partners=tuple(lasa["partners"]) if lasa else ())


def sample_content(cat: RxCatalogue, rng, want_lasa: bool, want_disambiguation: bool) -> tuple[list[Med], dict | None]:
    """Medicines for one prescription (and the disambiguation label, if any)."""
    n = int(rng.integers(3, 7))
    meds, used, disamb = [], set(), None
    lasa_stems = sorted(cat.lasa)
    if want_disambiguation:
        stems = [s for s in lasa_stems if cat.disambiguation_options(s)]
        s = stems[int(rng.integers(len(stems)))]
        opts = cat.disambiguation_options(s)
        i, clue, value, partner = opts[int(rng.integers(len(opts)))]
        meds.append(_med(cat, i, rng))
        used.add(s)
        disamb = {"written_brand": cat.products.name.iloc[i], "partner": partner, "clue": clue, "value": value,
                  "expected_more_likely": "written"}
    elif want_lasa:
        k = 1 if rng.random() < 0.8 else 2
        for s in rng.choice(lasa_stems, size=k, replace=False):
            idx = cat.by_stem[s]
            meds.append(_med(cat, int(idx[int(rng.integers(len(idx)))]), rng))
            used.add(s)
    while len(meds) < n:
        i = int(cat.safe_idx[int(rng.integers(len(cat.safe_idx)))])
        if cat.products.stem.iloc[i] in used:
            continue
        used.add(cat.products.stem.iloc[i])
        meds.append(_med(cat, i, rng))
    order = rng.permutation(len(meds))
    return [meds[j] for j in order], disamb


# ---------------------------------------------------------------- rendering

class Writer:
    """Draws text with one font family (bold/regular, optional narrow compression) and records line boxes."""

    def __init__(self, img: Image.Image, family: str):
        self.img, self.draw, self.family = img, ImageDraw.Draw(img), family
        self.boxes = []

    def font(self, size: int, bold: bool = False):
        return ImageFont.truetype(os.path.join(FONT_DIR, FONTS[self.family][1 if bold else 0]), size)

    def text(self, xy, s: str, size: int = 26, bold: bool = False, tag: str = "", fill=(20, 20, 20)) -> tuple:
        f = self.font(size, bold)
        x, y = xy
        if self.family == "narrow":
            l, t, r, b = f.getbbox(s)
            layer = Image.new("L", (max(r, 1) + 4, max(b, 1) + 4), 0)
            ImageDraw.Draw(layer).text((0, 0), s, font=f, fill=255)
            w = max(1, int(layer.width * NARROW))
            layer = layer.resize((w, layer.height))
            ink = Image.new("RGB", layer.size, fill)
            self.img.paste(ink, (int(x), int(y)), layer)
            box = (int(x), int(y), int(x) + w, int(y) + layer.height)
        else:
            self.draw.text((x, y), s, font=f, fill=fill)
            l, t, r, b = self.draw.textbbox((x, y), s, font=f)
            box = (l, t, r, b)
        if tag:
            self.boxes.append({"tag": tag, "text": s, "box": [int(v) for v in box]})
        return box

    def line(self, a, b, width=2, fill=(60, 60, 60)):
        self.draw.line([a, b], width=width, fill=fill)


def _people(rng) -> dict:
    return {"doctor": f"Dr. {rng.choice(FIRST)} {rng.choice(LAST)} (fictional)",
            "reg": f"Reg. No. TEST-{int(rng.integers(10000, 99999))}",
            "clinic": f"{rng.choice(LAST)} {rng.choice(['Clinic', 'Health Centre', 'Polyclinic'])}",
            "town": str(rng.choice(TOWNS)),
            "patient": f"Test Patient {int(rng.integers(1000, 9999))}",
            "age": int(rng.integers(5, 85)), "sex": str(rng.choice(["M", "F"])),
            "date": f"{int(rng.integers(1, 28)):02d}/{int(rng.integers(1, 12)):02d}/2026"}


def render(template: str, family: str, meds: list[Med], rng) -> tuple[Image.Image, list[dict], dict]:
    """Draw one prescription. Returns (image, text boxes, fictional header details)."""
    img = Image.new("RGB", PAGE, (252, 252, 248))
    w = Writer(img, family)
    p = _people(rng)
    W, H = PAGE
    y = 60
    if template in ("clinic_letterhead", "numbered_list"):
        w.text((70, y), p["clinic"], 44, bold=True, tag="header")
        w.text((70, y + 60), f"{p['doctor']}  MBBS, MD  |  {p['reg']}", 24, tag="header")
        w.text((70, y + 95), f"{p['town']}  |  Ph: 00000-00000", 22, tag="header")
        y += 150
        w.line((60, y), (W - 60, y), 3)
    elif template == "hospital_opd":
        w.text((70, y), f"{p['town'].upper()} GENERAL HOSPITAL (FICTIONAL)", 36, bold=True, tag="header")
        w.text((70, y + 52), "OUT-PATIENT DEPARTMENT  -  OPD SLIP", 26, tag="header")
        w.text((W - 420, y + 52), f"OPD No: {int(rng.integers(100000, 999999))}", 24, tag="header")
        y += 110
        w.line((60, y), (W - 60, y), 3)
    elif template == "e_prescription":
        w.draw.rectangle((50, 40, W - 50, 190), outline=(30, 60, 120), width=3)
        w.text((70, 60), "e-Prescription", 40, bold=True, tag="header", fill=(30, 60, 120))
        w.text((70, 115), f"{p['doctor']}  |  {p['reg']}  |  {p['clinic']}", 22, tag="header")
        y = 210
    else:  # pharmacy_bill, table
        title = "TAX INVOICE / CASH MEMO" if template == "pharmacy_bill" else "PRESCRIPTION"
        w.text((70, y), f"{p['clinic']} {'Pharmacy' if template == 'pharmacy_bill' else ''}".strip(), 40, bold=True,
               tag="header")
        w.text((70, y + 55), title, 26, tag="header")
        y += 100
        w.line((60, y), (W - 60, y), 3)
    y += 25
    w.text((70, y), f"Patient: {p['patient']}   Age/Sex: {p['age']}/{p['sex']}   Date: {p['date']}", 24, tag="patient")
    y += 60
    if template not in ("pharmacy_bill",):
        w.text((70, y), "Rx", 44, bold=True, tag="rx_symbol")
        y += 70

    med_boxes = []
    if template in ("table", "pharmacy_bill", "e_prescription"):
        cols = ([("#", 70), ("Medicine", 120), ("Dose", 700), ("Duration", 880)] if template != "pharmacy_bill"
                else [("#", 70), ("Item", 120), ("Qty", 760), ("MRP", 860), ("Amount", 990)])
        for name, x in cols:
            w.text((x, y), name, 24, bold=True)
        y += 40
        w.line((60, y), (W - 60, y), 2)
        y += 15
        for k, m in enumerate(meds, start=1):
            w.text((70, y), str(k), 26)
            box = w.text((120, y), m.text, 26, tag="medicine")
            if template == "pharmacy_bill":
                q, mrp = int(rng.integers(1, 4)), float(rng.integers(20, 400))
                w.text((760, y), str(q), 24)
                w.text((860, y), f"{mrp:.2f}", 24)
                w.text((990, y), f"{q * mrp:.2f}", 24)
            else:
                w.text((700, y), m.dosing, 24)
                w.text((880, y), m.duration, 24)
            med_boxes.append(box)
            y += 58
        if template == "pharmacy_bill":
            w.line((60, y), (W - 60, y), 2)
            w.text((860, y + 15), "Total: (fictional)", 24, bold=True)
            y += 60
    else:
        for k, m in enumerate(meds, start=1):
            prefix = f"{k}. " if template == "numbered_list" else ""
            box = w.text((90, y), prefix + m.text, 28, bold=template == "hospital_opd", tag="medicine")
            med_boxes.append(box)
            w.text((130, y + 40), f"{m.dosing}   {m.duration}   {m.instruction}".strip(), 22)
            y += 92
    y = max(y + 40, H - 260)
    if template != "pharmacy_bill":
        w.text((W - 420, y), "Signature: ____________", 24)
        w.text((W - 420, y + 40), p["doctor"], 20)
    w.text((70, H - 70), FOOTER, 18, fill=(120, 120, 120))
    return img, w.boxes, p
