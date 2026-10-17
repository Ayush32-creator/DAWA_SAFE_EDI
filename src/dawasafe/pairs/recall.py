"""Blocking recall: what share of ground-truth LASA pairs survive blocking?

Only pairs whose two brands were found in A-Z can be recalled (team rule:
``use_kaggle_tasks``). Each brand is mapped to the stem/variant of its
matched A-Z product (``kaggle_name``), i.e. the name as it exists in the
catalogue. Brands matched only as a generic name (e.g. Dobutamine) have no
brand stem in the catalogue and are reported as not evaluable.

A pair is recalled if
- different stems: the pair key is among the cross-stem candidate keys;
- same stem, different variant: the extension pair is among the candidates.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from dawasafe.data.brand_parser import parse_name


def ground_truth_units(test: pd.DataFrame) -> pd.DataFrame:
    """Map each test pair to (stem, variant) on both sides and mark if it can be evaluated."""
    recs = []
    for r in test.to_dict("records"):
        rec = {"pair_id": r["pair_id"], "sheet": r["sheet"], "brand_a": r["brand_a"], "brand_b": r["brand_b"],
               "same_drug_pair": bool(r.get("same_drug_pair", False))}
        reason = ""
        if not r.get("use_kaggle_tasks", False):
            outside = "outside_kaggle" in (r["in_kaggle_a"], r["in_kaggle_b"])
            missing = any(r[f"in_kaggle_{s}"] not in ("outside_kaggle", "exact", "fuzzy", "generic_name",
                                                      "reviewed_match") for s in "ab")
            reason = ("brand not found in A-Z" if missing or not outside
                      else "brand exists only outside Kaggle (team note)")
        elif "generic_name" in (r["in_kaggle_a"], r["in_kaggle_b"]):
            reason = "matched only as a generic name"
        elif "mohneesh7" in (r.get("kaggle_source_a"), r.get("kaggle_source_b")):
            reason = "found only in mohneesh7 (no A-Z stem)"
        for s in "ab":
            p = parse_name(r[f"kaggle_name_{s}"]) if isinstance(r[f"kaggle_name_{s}"], str) else {}
            rec[f"stem_{s}"] = p.get("stem", "")
            rec[f"variant_{s}"] = p.get("variant", "")
        if not reason and rec["stem_a"] == rec["stem_b"] and rec["variant_a"] == rec["variant_b"]:
            reason = "both brands map to the same stem and variant"
        rec["evaluable"] = reason == ""
        rec["not_evaluable_reason"] = reason
        recs.append(rec)
    return pd.DataFrame(recs)


def blocking_recall(units: pd.DataFrame, stem_index: dict, keys: np.ndarray, flags: dict,
                    ext: pd.DataFrame) -> pd.DataFrame:
    """Add pair_kind, recalled and one column per blocker to ``units``.

    ``stem_index`` maps stem -> row id; ``keys``/``flags`` come from
    blocking.cross_stem_candidates; ``ext`` has stem, variant_a < variant_b.
    """
    n = len(stem_index)
    ext_keys = set(zip(ext["stem"], ext["variant_a"], ext["variant_b"]))
    out = {"pair_kind": [], "recalled": [], **{b: [] for b in flags}}
    for r in units.to_dict("records"):
        if not r["evaluable"]:
            out["pair_kind"].append("")
            out["recalled"].append(pd.NA)
            for b in flags:
                out[b].append(pd.NA)
            continue
        if r["stem_a"] == r["stem_b"]:
            va, vb = sorted((r["variant_a"], r["variant_b"]))
            out["pair_kind"].append("extension")
            out["recalled"].append((r["stem_a"], va, vb) in ext_keys)
            for b in flags:
                out[b].append(False)
            continue
        out["pair_kind"].append("cross_stem")
        ia, ib = stem_index.get(r["stem_a"]), stem_index.get(r["stem_b"])
        pos = -1
        if ia is not None and ib is not None:
            key = min(ia, ib) * n + max(ia, ib)
            j = np.searchsorted(keys, key)
            pos = j if j < len(keys) and keys[j] == key else -1
        out["recalled"].append(pos >= 0)
        for b in flags:
            out[b].append(bool(flags[b][pos]) if pos >= 0 else False)
    u = units.copy()
    u["pair_kind"] = out["pair_kind"]
    u["recalled"] = pd.array(out["recalled"], dtype="boolean")
    for b in flags:
        u[f"by_{b}"] = pd.array(out[b], dtype="boolean")
    return u
