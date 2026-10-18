"""Phase 5a: generate the synthetic prescription test set (1000 images + JSON labels).

Input:  data/processed/brands_clean.parquet, stems.parquet, stem_profiles.parquet
        data/ground_truth/indian_test_pairs.csv (known LASA brands)
Output: data/prescriptions/synthetic/rx_XXXX.jpg + rx_XXXX.json   (gitignored)
        data/prescriptions/synthetic/manifest.csv
        results/phase5_synthetic_summary.md, results/figures/phase5_samples.png

Design: dawasafe.rx.synth (module docstring). Fixed seed; difficulty, template and font are
balanced by cycling and shuffling, so each appears about equally often.

Run:  python scripts/phase5_generate.py [--n 1000]
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from PIL import Image

from dawasafe.risk.audit_filters import generic_named
from dawasafe.rx.degrade import DIFFICULTIES, degrade
from dawasafe.rx.synth import FONTS, TEMPLATES, RxCatalogue, render, sample_content
from dawasafe.utils import paths

SEED = 42
N = 1000
P_LASA = 0.5
P_DISAMB = 0.12            # share of all prescriptions (taken from the LASA half)
OUT = paths.DATA / "prescriptions" / "synthetic"


def main(n: int = N) -> None:
    rng = np.random.default_rng(SEED)
    brands = pd.read_parquet(paths.PROCESSED / "brands_clean.parquet",
                             columns=["name", "stem", "variant", "strength", "form", "is_discontinued",
                                      "is_junk", "is_exact_duplicate"])
    stems = pd.read_parquet(paths.PROCESSED / "stems.parquet", columns=["stem", "stem_display"])
    sprof = pd.read_parquet(paths.PROCESSED / "stem_profiles.parquet", columns=["primary_ingredients"])
    gen = {s for s, d, i in zip(stems.stem, stems.stem_display, sprof.primary_ingredients) if generic_named(d, i)}
    test = pd.read_csv(paths.GROUND_TRUTH / "indian_test_pairs.csv")
    cat = RxCatalogue(brands, test, gen)
    OUT.mkdir(parents=True, exist_ok=True)

    def balanced(values):
        v = np.array([values[i % len(values)] for i in range(n)], dtype=object)
        return v[rng.permutation(n)]

    diffs, temps, fams = balanced(DIFFICULTIES), balanced(TEMPLATES), balanced(list(FONTS))
    n_lasa, n_dis = int(round(P_LASA * n)), int(round(P_DISAMB * n))
    kind = np.array(["disambiguation"] * n_dis + ["lasa"] * (n_lasa - n_dis) + ["none"] * (n - n_lasa), dtype=object)
    kind = kind[rng.permutation(n)]

    rows, samples = [], {}
    for k in range(n):
        rid = f"rx_{k + 1:04d}"
        meds, disamb = sample_content(cat, rng, want_lasa=kind[k] != "none", want_disambiguation=kind[k] == "disambiguation")
        img, boxes, people = render(temps[k], fams[k], meds, rng)
        out_img, params = degrade(img, diffs[k], rng)
        out_img.save(OUT / f"{rid}.jpg", quality=95)
        label = {
            "rx_id": rid, "template": temps[k], "font": fams[k], "difficulty": diffs[k], "content": kind[k],
            "degradation": params, "fictional_header": people,
            "medicines": [{"line_text": m.text, "product_name": m.product_name, "stem": m.stem, "variant": m.variant,
                           "strength": m.strength, "form": m.form, "dosing": m.dosing, "duration": m.duration,
                           "instruction": m.instruction, "is_known_lasa": m.is_known_lasa,
                           "ground_truth_pairs": list(m.gt_pairs), "known_partners": list(m.partners)} for m in meds],
            "expected_alerts": [{"brand": m.product_name, "partner": p, "pair_id": pid}
                                for m in meds for p, pid in zip(m.partners, m.gt_pairs)],
            "disambiguation": disamb,
            "text_boxes_before_degradation": boxes,
            "note": "Synthetic test document with fictional people; medicine names are real A-Z brands.",
        }
        (OUT / f"{rid}.json").write_text(json.dumps(label, indent=1, ensure_ascii=False), encoding="utf-8")
        rows.append({"rx_id": rid, "template": temps[k], "font": fams[k], "difficulty": diffs[k], "content": kind[k],
                     "n_medicines": len(meds), "n_known_lasa": sum(m.is_known_lasa for m in meds),
                     "n_expected_alerts": len(label["expected_alerts"])})
        if diffs[k] not in samples:
            samples[diffs[k]] = out_img
        if (k + 1) % 100 == 0:
            print(f"{k + 1}/{n}", flush=True)
    man = pd.DataFrame(rows)
    man.to_csv(OUT / "manifest.csv", index=False)

    # sample montage (one per difficulty), downscaled
    thumbs = [samples[d].resize((samples[d].width * 500 // samples[d].height, 500)) for d in DIFFICULTIES if d in samples]
    mont = Image.new("RGB", (sum(t.width for t in thumbs) + 20 * (len(thumbs) - 1), 500), (255, 255, 255))
    x = 0
    for t in thumbs:
        mont.paste(t, (x, 0))
        x += t.width + 20
    (paths.RESULTS / "figures").mkdir(parents=True, exist_ok=True)
    mont.save(paths.RESULTS / "figures" / "phase5_samples.png")

    lines = ["# Phase 5a: synthetic prescriptions", "",
             f"Generated by `scripts/phase5_generate.py` (seed {SEED}). Images and labels: "
             "`data/prescriptions/synthetic/` (gitignored). All people and clinics are fictional; each page "
             "says so in its footer. Medicines are real A-Z brands.", "",
             f"- Prescriptions: **{len(man)}**; medicines: {man.n_medicines.sum():,} (3-6 each)",
             f"- Known LASA brand from the Indian ground truth on the page: {int((man.n_known_lasa > 0).sum())} "
             f"({(man.n_known_lasa > 0).mean():.0%}); expected alerts: {int(man.n_expected_alerts.sum())}",
             f"- Disambiguation cases (strength/form exists for the written brand but not its partner): "
             f"{int((man.content == 'disambiguation').sum())}",
             f"- Known LASA brands available: {len(cat.lasa)} stems", "",
             "| | count |", "|---|---|"]
    for col in ("difficulty", "template", "font", "content"):
        for v, c in man[col].value_counts().items():
            lines.append(f"| {col}: {v} | {c} |")
    lines += ["", "Sample images (clean, medium, hard): `results/figures/phase5_samples.png`.", ""]
    (paths.RESULTS / "phase5_synthetic_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    n_arg = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else N
    main(n_arg)
