"""Phase 1, step 4: parse the ISMP High-Alert Medications PDF(s).

Only the acute-care list is available in data/raw/. If a community/ambulatory
PDF is added later, append it to PDFS with setting='community' (its layout
must be checked first).

Output (git-ignored, ISMP licence): data/ground_truth/ismp_high_alert.csv

Run:  python scripts/phase1_parse_ismp_high_alert.py
"""
from __future__ import annotations

import pandas as pd

from dawasafe.data.ismp_high_alert import parse_high_alert_pdf
from dawasafe.utils import paths

PDFS = [
    (paths.ISMP_HIGH_ALERT_ACUTE_PDF, "acute", "ISMP List of High-Alert Medications in Acute Care Settings (2024)"),
]


def main() -> None:
    df = pd.concat([parse_high_alert_pdf(p, s, src) for p, s, src in PDFS], ignore_index=True)
    paths.GROUND_TRUTH.mkdir(parents=True, exist_ok=True)
    out = paths.GROUND_TRUTH / "ismp_high_alert.csv"
    df.to_csv(out, index=False)
    print(df.groupby(["setting", "type"]).size().to_string())
    print(f"wrote {out} ({len(df)} rows)")


if __name__ == "__main__":
    main()
