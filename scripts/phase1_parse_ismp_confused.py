"""Phase 1, step 3: parse the ISMP Confused Drug Names PDF.

Outputs (git-ignored, ISMP licence):
    data/interim/ismp_confused_directed.csv   every printed row (A -> B)
    data/ground_truth/ismp_confused_pairs.csv undirected, de-duplicated pairs
    data/interim/ismp_confused_spotcheck.csv  20 random pairs (seed 42) to check by hand

Run:  python scripts/phase1_parse_ismp_confused.py
"""
from __future__ import annotations

from dawasafe.data.ismp_confused import parse_confused_pdf
from dawasafe.utils import paths

SEED = 42


def main() -> None:
    directed, pairs = parse_confused_pdf(paths.ISMP_CONFUSED_PDF)
    paths.INTERIM.mkdir(parents=True, exist_ok=True)
    paths.GROUND_TRUTH.mkdir(parents=True, exist_ok=True)

    directed.to_csv(paths.INTERIM / "ismp_confused_directed.csv", index=False)
    pairs.to_csv(paths.GROUND_TRUTH / "ismp_confused_pairs.csv", index=False)
    spot = pairs.sample(20, random_state=SEED)[["page", "raw_a", "raw_b", "name_a", "name_b",
                                                "note_a", "note_b", "type_a", "type_b"]]
    spot.to_csv(paths.INTERIM / "ismp_confused_spotcheck.csv", index=False)

    print(f"directed rows printed in PDF : {len(directed)}")
    print(f"undirected pairs             : {len(pairs)}")
    print(f"  listed in both directions  : {pairs.symmetric.sum()}")
    print(f"  listed in one direction    : {(~pairs.symmetric).sum()}")
    print(f"  newly added (*)            : {pairs.is_new.sum()}")
    print(f"  same name once notes removed: {pairs.same_name_after_clean.sum()}")
    print("type combinations:")
    print(pairs.groupby(["type_a", "type_b"]).size().to_string())


if __name__ == "__main__":
    main()
