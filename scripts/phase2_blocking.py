"""Phase 2, blocking: candidate pairs and blocking recall.

Input:  data/processed/stems.parquet, data/processed/brands_clean.parquet
        data/ground_truth/indian_test_pairs.csv
Output: data/processed/candidate_pairs.parquet
            pair_type   'cross_stem' | 'extension'
            stem_id_a, stem_id_b   row ids into stems.parquet
            stem_a, stem_b         (dictionary-encoded; equal for extension pairs)
            variant_a, variant_b   ('' for cross-stem pairs: variants are compared separately)
            by_tfidf, by_lev, by_jw, by_jw_rev, by_phonetic, by_prefix   (cross-stem pairs)
            tfidf_cos              (cross-stem pairs; NaN for extension pairs)
        results/phase2_blocking_recall.json, results/phase2_blocking_recall_pairs.csv,
        results/phase2_blocking_report.md

Run:  python scripts/phase2_blocking.py          (about 22 min on an 8-core CPU, < 1.5 GB RAM)
      python scripts/phase2_blocking_recall.py   (recall only, from the saved candidates, < 1 min)
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from dawasafe.pairs import blocking
from dawasafe.pairs.recall import blocking_recall, ground_truth_units
from dawasafe.utils import paths

TARGET_RECALL = 0.90
RECALL_JSON = paths.RESULTS / "phase2_blocking_recall.json"

SCHEMA = pa.schema([
    ("pair_type", pa.dictionary(pa.int8(), pa.string())),
    ("stem_id_a", pa.int32()), ("stem_id_b", pa.int32()),
    ("stem_a", pa.dictionary(pa.int32(), pa.string())),
    ("stem_b", pa.dictionary(pa.int32(), pa.string())),
    ("variant_a", pa.dictionary(pa.int32(), pa.string())),
    ("variant_b", pa.dictionary(pa.int32(), pa.string())),
    *[(f"by_{b}", pa.bool_()) for b in blocking.BLOCKERS],
    ("tfidf_cos", pa.float32()),
])


def _dict(idx, values) -> pa.DictionaryArray:
    return pa.DictionaryArray.from_arrays(pa.array(idx, type=pa.int32()), pa.array(values, type=pa.string()))


def _const_dict(n: int, value: str, idx_type=pa.int32()) -> pa.DictionaryArray:
    return pa.DictionaryArray.from_arrays(pa.array(np.zeros(n, dtype=np.int32 if idx_type == pa.int32() else np.int8),
                                                   type=idx_type), pa.array([value]))


def write_candidates(path, stems: np.ndarray, cross: dict, ext: pd.DataFrame, stem_index: dict) -> None:
    """Write cross-stem and extension pairs with a shared schema (cross-stem rows first, sorted by key)."""
    a, b = blocking.from_keys(cross["keys"], cross["n"])
    m = len(a)
    cross_tbl = pa.Table.from_arrays([
        _const_dict(m, "cross_stem", pa.int8()), pa.array(a), pa.array(b),
        _dict(a, stems), _dict(b, stems), _const_dict(m, ""), _const_dict(m, ""),
        *[pa.array(cross["flags"][bl]) for bl in blocking.BLOCKERS],
        pa.array(cross["tfidf_cos"]),
    ], schema=SCHEMA)
    ids = ext["stem"].map(stem_index).to_numpy(dtype=np.int32)
    k = len(ext)
    variants = pd.Index(pd.unique(np.concatenate([ext["variant_a"].to_numpy(), ext["variant_b"].to_numpy()])))
    ext_tbl = pa.Table.from_arrays([
        _const_dict(k, "extension", pa.int8()), pa.array(ids), pa.array(ids),
        _dict(ids, stems), _dict(ids, stems),
        _dict(variants.get_indexer(ext["variant_a"]), variants), _dict(variants.get_indexer(ext["variant_b"]), variants),
        *[pa.array(np.zeros(k, dtype=bool)) for _ in blocking.BLOCKERS],
        pa.array(np.full(k, np.nan, dtype=np.float32)),
    ], schema=SCHEMA)
    with pq.ParquetWriter(path, SCHEMA) as w:
        w.write_table(cross_tbl)
        w.write_table(ext_tbl)


def build_candidates(log) -> tuple[np.ndarray, dict, pd.DataFrame]:
    """Run all blockers and write candidate_pairs.parquet. Returns (stems, cross, ext)."""
    stems_s = pd.read_parquet(paths.PROCESSED / "stems.parquet", columns=["stem"])["stem"].astype(str)
    stems = stems_s.to_numpy()
    stem_index = {s: i for i, s in enumerate(stems)}
    log(f"stems: {len(stems):,}")
    cross = blocking.cross_stem_candidates(stems_s, log=log)
    log(f"cross-stem candidates: {len(cross['keys']):,}")
    brands = pd.read_parquet(paths.PROCESSED / "brands_clean.parquet",
                             columns=["stem", "variant", "is_junk", "is_exact_duplicate"])
    units = brands.loc[~brands["is_junk"] & ~brands["is_exact_duplicate"], ["stem", "variant"]]
    ext = blocking.extension_pairs(units)
    ext = ext[ext["stem"].isin(stem_index)]
    log(f"extension candidates: {len(ext):,}")
    write_candidates(paths.PROCESSED / "candidate_pairs.parquet", stems, cross, ext, stem_index)
    log("wrote candidate_pairs.parquet")
    return stems, cross, ext


def load_candidates() -> tuple[np.ndarray, dict, pd.DataFrame]:
    """Read stems and candidate_pairs.parquet back into (stems, cross, ext) without re-blocking."""
    stems = pd.read_parquet(paths.PROCESSED / "stems.parquet", columns=["stem"])["stem"].astype(str).to_numpy()
    n = len(stems)
    t = pq.read_table(paths.PROCESSED / "candidate_pairs.parquet",
                      columns=["pair_type", "stem_id_a", "stem_id_b", "variant_a", "variant_b",
                               *[f"by_{b}" for b in blocking.BLOCKERS]])
    is_cross = (t.column("pair_type").to_pandas().astype(str) == "cross_stem").to_numpy()
    a = t.column("stem_id_a").to_numpy()[is_cross].astype(np.int64)
    b = t.column("stem_id_b").to_numpy()[is_cross].astype(np.int64)
    keys = a * n + b
    order = np.argsort(keys, kind="stable")
    flags = {bl: t.column(f"by_{bl}").to_numpy(zero_copy_only=False)[is_cross][order] for bl in blocking.BLOCKERS}
    ext_ids = t.column("stem_id_a").to_numpy()[~is_cross]
    ext = pd.DataFrame({"stem": stems[ext_ids],
                        "variant_a": t.column("variant_a").to_pandas().astype(str).to_numpy()[~is_cross],
                        "variant_b": t.column("variant_b").to_pandas().astype(str).to_numpy()[~is_cross]})
    return stems, {"keys": keys[order], "n": n, "flags": flags}, ext


def evaluate_recall(stems: np.ndarray, cross: dict, ext: pd.DataFrame, blocking_runtime_s) -> dict:
    """Blocking recall on the Indian test pairs (confidently matched pairs only); writes the reports."""
    stem_index = {s: i for i, s in enumerate(stems)}
    test = pd.read_csv(paths.GROUND_TRUTH / "indian_test_pairs.csv")
    rec = blocking_recall(ground_truth_units(test), stem_index, cross["keys"], cross["flags"], ext)
    rec.to_csv(paths.RESULTS / "phase2_blocking_recall_pairs.csv", index=False)
    ev = rec[rec["evaluable"]]
    recall = float(ev["recalled"].astype(bool).mean())
    by_kind = ev.groupby("pair_kind")["recalled"].agg(["sum", "count"])
    alone = {b: float(ev[f"by_{b}"].fillna(False).astype(bool).mean()) for b in blocking.BLOCKERS}
    n_cross = len(cross["keys"])
    summary = {
        "test_pairs": int(len(rec)),
        "evaluable_pairs": int(len(ev)),
        "not_evaluable": rec.loc[~rec["evaluable"], "not_evaluable_reason"].value_counts().to_dict(),
        "recall": round(recall, 4),
        "recall_without_same_drug_pairs": round(float(ev.loc[~ev["same_drug_pair"], "recalled"].astype(bool).mean()), 4),
        "recall_by_kind": {k: {"recalled": int(v["sum"]), "pairs": int(v["count"])} for k, v in by_kind.iterrows()},
        "share_found_by_each_blocker": {b: round(v, 4) for b, v in alone.items()},
        "target_recall": TARGET_RECALL,
        "candidate_pairs": {"cross_stem": n_cross, "extension": int(len(ext)), "total": int(n_cross + len(ext))},
        "cross_stem_by_blocker": {b: int(cross["flags"][b].sum()) for b in blocking.BLOCKERS},
        "n_stems": int(len(stems)),
        "all_stem_pairs": int(len(stems) * (len(stems) - 1) // 2),
        "parameters": {"tfidf_k": blocking.TFIDF_K, "tfidf_ngrams": list(blocking.TFIDF_NGRAMS),
                       "knn_k": blocking.KNN_K, "knn_scorers": list(blocking.KNN_SCORERS),
                       "prefix_len": blocking.PREFIX_LEN, "prefix_top_m": blocking.PREFIX_TOP_M,
                       "phonetic": "Metaphone (jellyfish), all pairs within a code"},
        "blocking_runtime_s": blocking_runtime_s,
    }
    RECALL_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    missed = ev[~ev["recalled"].astype(bool)][["pair_id", "brand_a", "brand_b", "stem_a", "variant_a",
                                                "stem_b", "variant_b", "pair_kind"]]
    lines = [
        "# Phase 2: Candidate pairs and blocking recall", "",
        "Generated by `scripts/phase2_blocking.py` (recall also by `scripts/phase2_blocking_recall.py`).", "",
        f"- Stems: {len(stems):,} (all pairs would be {summary['all_stem_pairs']:,})",
        f"- Cross-stem candidates: **{n_cross:,}** ({n_cross / summary['all_stem_pairs']:.4%} of all pairs)",
        "  - per blocker (overlapping): " + ", ".join(f"{b} {v:,}" for b, v in summary["cross_stem_by_blocker"].items()),
        f"- Extension candidates (same stem, different variant): **{len(ext):,}**",
        f"- Total candidate pairs: **{n_cross + len(ext):,}**",
        f"- Blocking runtime: {blocking_runtime_s} s", "",
        "## Blocking recall on the Indian ground truth", "",
        "Only pairs with both brands confidently matched to A-Z are evaluated (team decision, see "
        "`results/data_issues.md`).", "",
        f"- Test pairs: {len(rec)}; evaluable: **{len(ev)}**",
        f"- Not evaluable: {summary['not_evaluable']}",
        f"- **Recall: {recall:.1%}** (target {TARGET_RECALL:.0%}); "
        f"without same-drug pairs: {summary['recall_without_same_drug_pairs']:.1%}",
        f"- By kind: {summary['recall_by_kind']}",
        "- Share of evaluable pairs each blocker finds: "
        + ", ".join(f"{b} {v:.1%}" for b, v in alone.items()), "",
        f"Parameters: {summary['parameters']}", "",
        "### Missed pairs", "",
        missed.to_markdown(index=False) if len(missed) else "(none)", "",
    ]
    (paths.RESULTS / "phase2_blocking_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return summary


def main(recall_only: bool = False) -> None:
    t0 = time.time()
    log = lambda msg: print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)
    if recall_only:
        stems, cross, ext = load_candidates()
        prev = json.loads(RECALL_JSON.read_text()) if RECALL_JSON.exists() else {}
        runtime = prev.get("blocking_runtime_s", prev.get("runtime_s"))
    else:
        stems, cross, ext = build_candidates(log)
        runtime = round(time.time() - t0)
    evaluate_recall(stems, cross, ext, runtime)


if __name__ == "__main__":
    main()
