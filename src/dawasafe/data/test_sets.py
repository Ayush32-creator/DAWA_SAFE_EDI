"""Split the matched ground truth into the evaluation sets (CLAUDE.md, Phase 1 step 6).

Rules, applied to every pair:
- ``likely_us_brand == Yes``        -> excluded from the Indian name test
- ``use_for == Packaging only``     -> excluded (names are not similar; a
                                       reported limitation)
- ``use_for == Strength confusion`` -> excluded; goes to strength_pairs
- identical brand names             -> excluded; goes to same_name_pairs
  (same normalised name key on both sides, e.g. Medzol/Medzol, Oceph/Oceph)

Everything else is the Indian name test set. A pair can have several
exclusion reasons; all are recorded in ``exclusion_reasons``.

Team decisions (review of Phase 1, 2026-10-16) are recorded in the constants
below so they stay visible and reproducible:
- P03 (Ac2 / Ac-2) is forced into the name test set.
- Same-drug pairs (different_drug == No) stay in the test set, tagged
  ``same_drug_pair``; Phase 4 reports RQ2 with and without them.
- Name-only pairs (a brand not found in Kaggle) are still used for the
  RQ2/RQ3 name tests (``use_name_test``); only danger scoring and blocking
  recall need both brands in Kaggle (``use_kaggle_tasks``).
- When A-Z has a different drug under the same brand name, both values are
  kept and the current A-Z one is used for danger scoring (``generic_current``).

Team decisions of 2026-10-17 (quick confirmation sheet completed):
- A brand the team found outside Kaggle (pharmacy websites; product and
  composition in the sheet's notes) is ``outside_kaggle``: still not in
  Kaggle, so not usable for blocking recall, but its composition is known, so
  the pair can be used for danger scoring (``use_danger_scoring``).
- :data:`TEAM_BRAND_REUSE` lists the brands the team classes as brand-name
  reuse (one name, different drugs over time or across companies).
"""
from __future__ import annotations

import pandas as pd

from dawasafe.data.ground_truth import composition_agreement, uncheckable_generic
from dawasafe.data.normalize import key_alnum, parse_gt_generic

# match statuses that count as "found in Kaggle"
FOUND = {"exact", "fuzzy", "generic_name", "reviewed_match"}
NOT_FOUND = {"needs_review", "not_found", "reviewed_not_found"}
# brands confirmed by the team to exist outside the Kaggle tables (composition from the team note)
OUTSIDE = "outside_kaggle"

# pair_id -> reason. These pairs go to the name test set even if a rule would exclude them.
FORCE_NAME_TEST = {
    "P03": "team decision 2026-10-16: Ac2 vs Ac-2 differ only by a hyphen and contain different drugs",
}

# (pair_id, side) -> (corrected generic, note). Published values are never overwritten;
# the correction sits in generic_corrected_* with status 'pending_review' until the
# team confirms it through the review sheet.
PENDING_CORRECTIONS = {
    ("M29", "b"): ("chlorpromazine",
                   "A-Z lists Clozine as chlorpromazine; the sheet assumes clomipramine. "
                   "Published value kept; awaiting team confirmation."),
}


# (pair_id, side) whose published generic the workbook notes itself flag as wrong.
# Listed explicitly: the notes are per pair, not per brand, so keyword matching
# on them mislabels brands (e.g. W06's note is about Loran-D's class, not Loram).
NOTED_SOURCE_ERRORS = {
    ("W20", "b"): "Perinorm: note says the source generic looks wrong (metoclopramide in India)",
    ("P32", "b"): "Misoprost: note says it is usually misoprostol",
}

# (pair_id, side) -> evidence. Brands the team classes as brand-name reuse
# (team decision 2026-10-17). Listed even when the pair is not in the Indian
# name test set (Oceph/Oceph is a same-name pair).
TEAM_BRAND_REUSE = {
    ("M05", "a"): "Dan: published diclofenac; A-Z 'Dan 50mg Injection' is nandrolone decanoate",
    ("W06", "a"): "Loram: published losartan + ramipril; A-Z 'Loram 2mg Tablet' is lorazepam "
                  "(another Loram product is desloratadine + montelukast)",
    ("M35", "a"): "Oceph: one name, three drugs: published cefdinir and cefixime (M35); A-Z has "
                  "Oceph syrup = cefdinir and Oceph 500 capsule = cefalexin",
    ("M35", "b"): "Oceph: published cefixime; A-Z 'Oceph 500mg Capsule' is cefalexin",
    ("M20", "a"): "Oceoh, probably a typo for Oceph: published cefixime; current Oceph 500 contains "
                  "cefalexin (team note; the typo is not confirmed, so Oceoh stays not found)",
    ("M36", "a"): "Acnesol: published erythromycin; current Acnesol gel is clindamycin 1%",
    ("M34", "a"): "Acensol, probably a typo for Acnesol: published erythromycin; current Acnesol is "
                  "clindamycin (team note; Acensol stays not found)",
    ("M36", "b"): "Acnesol-T: published erythromycin + tretinoin; no such product found, the current "
                  "Acnesol range is clindamycin-based (team note)",
}
# (pair_id, side) -> evidence. Published generic confirmed outdated or wrong by the team.
TEAM_SOURCE_ERRORS = {
    ("M29", "b"): "Clozine: team confirmed chlorpromazine (pharmacy listings); published clomipramine",
}


def _is_yes(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str).str.strip().str.lower().eq("yes")


def _blank(v) -> bool:
    return v is None or (isinstance(v, float) and pd.isna(v)) or (isinstance(v, str) and not v.strip())


def _disagrees(published, composition) -> bool:
    """True if a reviewed composition shares no ingredient with the published generic.

    False when either side is unknown (no published generic, '(verify)', or a
    category that cannot be checked such as 'Ayurvedic medicine').
    """
    if _blank(composition):
        return False
    gt = parse_gt_generic(published)
    if not gt or uncheckable_generic(gt):
        return False
    return composition_agreement(gt, parse_gt_generic(str(composition).replace(" + ", "+"))) == "none"


def identical_name(brand_a: str, brand_b: str) -> bool:
    """True if two brand names are the same after normalisation (case, hyphens, forms, strengths)."""
    return key_alnum(brand_a) == key_alnum(brand_b)


# ---------------------------------------------------------------- review decisions

def apply_review(matched: pd.DataFrame, decisions: pd.DataFrame | None) -> pd.DataFrame:
    """Apply completed review decisions (from scripts/phase1_merge_review.py).

    ``decisions`` has one row per decided brand (from review.read_quick_confirm)
    with columns: pair_id, side, decision_match ('suggested_correct' |
    'not_found' | ''), resolved_kaggle_name, resolved_kaggle_composition,
    resolved_source ('A-Z' | 'mohneesh7'),
    decision_composition_source ('published' | 'kaggle' | 'other' | ''),
    decision_composition_text, reviewer. Undecided rows are skipped.
    The automated match columns are kept in ``auto_in_kaggle_a/b``.
    """
    df = matched.copy()
    for s in "ab":
        df[f"auto_in_kaggle_{s}"] = df[f"in_kaggle_{s}"]
        # which table the match is in: A-Z (default) or mohneesh7 (confirmed via quick_confirm)
        df[f"kaggle_source_{s}"] = ["A-Z" if st in FOUND else "" for st in df[f"in_kaggle_{s}"]]
        df[f"review_composition_source_{s}"] = ""
        df[f"review_composition_text_{s}"] = ""
        df[f"reviewer_{s}"] = ""
        df[f"external_name_{s}"] = ""
        df[f"external_composition_{s}"] = ""
        df[f"note_lookup_{s}"] = ""
    if decisions is None or decisions.empty:
        return df
    pos = {pid: i for i, pid in enumerate(df["pair_id"])}
    for d in decisions.itertuples(index=False):
        # a correction row has a composition decision but no match decision
        if d.pair_id not in pos or (_blank(d.decision_match) and _blank(d.decision_composition_source)):
            continue
        i, s = pos[d.pair_id], d.side
        row = df.index[i]
        note_lookup = getattr(d, "note_lookup", "")
        df.loc[row, f"note_lookup_{s}"] = "" if _blank(note_lookup) else note_lookup
        if d.decision_match == "not_found":
            df.loc[row, f"in_kaggle_{s}"] = "reviewed_not_found"
            df.loc[row, [f"kaggle_name_{s}", f"kaggle_composition_{s}", f"kaggle_source_{s}",
                         f"kaggle_all_compositions_{s}"]] = ["", "", "", ""]
            df.loc[row, f"composition_conflict_{s}"] = False
        elif d.decision_match == OUTSIDE:
            df.loc[row, f"in_kaggle_{s}"] = OUTSIDE
            df.loc[row, [f"kaggle_name_{s}", f"kaggle_composition_{s}", f"kaggle_source_{s}",
                         f"kaggle_all_compositions_{s}"]] = ["", "", "", ""]
            comp = "" if _blank(d.resolved_kaggle_composition) else d.resolved_kaggle_composition
            df.loc[row, f"external_name_{s}"] = d.resolved_kaggle_name
            df.loc[row, f"external_composition_{s}"] = comp
            df.loc[row, f"composition_conflict_{s}"] = _disagrees(df.loc[row, f"generic_{s}"], comp)
        elif not _blank(d.decision_match):
            df.loc[row, f"in_kaggle_{s}"] = "reviewed_match"
            if not _blank(d.resolved_kaggle_name):
                df.loc[row, f"kaggle_name_{s}"] = d.resolved_kaggle_name
                df.loc[row, f"kaggle_composition_{s}"] = d.resolved_kaggle_composition
                df.loc[row, f"kaggle_all_compositions_{s}"] = d.resolved_kaggle_composition
                src = getattr(d, "resolved_source", "")
                df.loc[row, f"kaggle_source_{s}"] = src if not _blank(src) else "A-Z"
                df.loc[row, f"composition_conflict_{s}"] = _disagrees(df.loc[row, f"generic_{s}"],
                                                                      d.resolved_kaggle_composition)
        if not _blank(d.decision_composition_source):
            df.loc[row, f"review_composition_source_{s}"] = d.decision_composition_source
            df.loc[row, f"review_composition_text_{s}"] = "" if _blank(d.decision_composition_text) \
                else d.decision_composition_text
            # the team has decided which composition applies: no longer an open conflict
            df.loc[row, f"composition_conflict_{s}"] = False
        df.loc[row, f"reviewer_{s}"] = d.reviewer
    return df


# ---------------------------------------------------------------- derived columns

def add_decision_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add corrected/current generic columns and usage tags (see module docstring).

    generic_corrected_{a,b}         team correction (published value untouched)
    generic_corrected_status_{a,b}  pending_review | confirmed | rejected | ''
    generic_current_{a,b}           composition to use for danger scoring
    generic_current_source_{a,b}    review_published | review_kaggle | review_other |
                                    team_note (brand outside Kaggle) |
                                    az_current (brand-name reuse / conflict) |
                                    verified_from_kaggle | published
    """
    df = df.copy()
    for s in "ab":
        corr, corr_status, cur, cur_src = [], [], [], []
        for r in df.itertuples(index=False):
            rd = r._asdict()
            pending = PENDING_CORRECTIONS.get((rd["pair_id"], s))
            rev_src = rd.get(f"review_composition_source_{s}", "") or ""
            rev_txt = rd.get(f"review_composition_text_{s}", "") or ""
            # team correction
            c, cs = "", ""
            if pending:
                c, cs = pending[0], "pending_review"
                if rev_src == "kaggle":
                    cs = "confirmed"
                elif rev_src == "published":
                    cs = "rejected"
                elif rev_src == "other" and not _blank(rev_txt):
                    c, cs = rev_txt, "confirmed"
            elif rev_src == "other" and not _blank(rev_txt):
                c, cs = rev_txt, "confirmed"
            corr.append(c)
            corr_status.append(cs)
            # composition used for danger scoring
            kg = rd.get(f"kaggle_composition_{s}")
            if rev_src == "published":
                cur.append(rd[f"generic_{s}"]); cur_src.append("review_published")
            elif rev_src == "kaggle" and not _blank(kg):
                cur.append(kg); cur_src.append("review_kaggle")
            elif rev_src == "other" and not _blank(rev_txt):
                cur.append(rev_txt); cur_src.append("review_other")
            elif rd[f"in_kaggle_{s}"] == OUTSIDE and not _blank(rd.get(f"external_composition_{s}")):
                cur.append(rd[f"external_composition_{s}"]); cur_src.append("team_note")
            elif bool(rd[f"composition_conflict_{s}"]) and not _blank(kg):
                cur.append(kg); cur_src.append("az_current")
            elif not _blank(rd.get(f"generic_verified_{s}")):
                cur.append(rd[f"generic_verified_{s}"]); cur_src.append("verified_from_kaggle")
            else:
                cur.append(rd[f"generic_{s}"]); cur_src.append("published")
        df[f"generic_corrected_{s}"] = corr
        df[f"generic_corrected_status_{s}"] = corr_status
        df[f"generic_current_{s}"] = cur
        df[f"generic_current_source_{s}"] = cur_src
    df["same_drug_pair"] = df["different_drug"].fillna("").astype(str).str.strip().eq("No")
    return df


def build_test_sets(matched: pd.DataFrame, decisions: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """Return {'indian_test', 'strength', 'same_name', 'excluded', 'all'} tables."""
    df = add_decision_columns(apply_review(matched, decisions))
    use_for = df["use_for"].fillna("").str.strip()
    df["is_same_name"] = [identical_name(a, b) for a, b in zip(df.brand_a, df.brand_b)]
    df["is_strength"] = use_for.eq("Strength confusion")
    forced = df["pair_id"].isin(FORCE_NAME_TEST)
    flags = {
        "likely_us_brand": _is_yes(df["likely_us_brand"]),
        "packaging_only": use_for.eq("Packaging only"),
        "strength_confusion": df["is_strength"],
        "identical_name": df["is_same_name"] & ~df["is_strength"],
    }
    df["exclusion_reasons"] = [
        "" if forced.iloc[i] else "; ".join(name for name, f in flags.items() if f.iloc[i])
        for i in range(len(df))
    ]
    df["inclusion_override"] = df["pair_id"].map(FORCE_NAME_TEST).fillna("")
    df["both_found_in_kaggle"] = df["in_kaggle_a"].isin(FOUND) & df["in_kaggle_b"].isin(FOUND)
    known = {s: df[f"in_kaggle_{s}"].isin(FOUND)
             | (df[f"in_kaggle_{s}"].eq(OUTSIDE) & df[f"external_composition_{s}"].fillna("").ne(""))
             for s in "ab"}
    df["both_composition_known"] = known["a"] & known["b"]
    # a conflict the team has already classed (reuse / source error) is not an open question
    team_classed = {s: pd.Series([(p, s) in TEAM_BRAND_REUSE or (p, s) in TEAM_SOURCE_ERRORS
                                  for p in df["pair_id"]], index=df.index) for s in "ab"}
    df["any_needs_review"] = (df["in_kaggle_a"].isin({"needs_review", "not_found"})
                              | df["in_kaggle_b"].isin({"needs_review", "not_found"})
                              | (df["composition_conflict_a"].astype(bool) & ~team_classed["a"])
                              | (df["composition_conflict_b"].astype(bool) & ~team_classed["b"])
                              | df["generic_corrected_status_a"].eq("pending_review")
                              | df["generic_corrected_status_b"].eq("pending_review"))
    included = df["exclusion_reasons"] == ""
    df["use_name_test"] = included                                # RQ2/RQ3: all included pairs
    df["use_kaggle_tasks"] = included & df["both_found_in_kaggle"]  # blocking recall (needs A-Z stems)
    df["use_danger_scoring"] = included & df["both_composition_known"]  # Kaggle or team-note composition
    same_name = flags["identical_name"] & ~forced
    return {
        "all": df,
        "indian_test": df[included].reset_index(drop=True),
        "strength": df[df["is_strength"]].reset_index(drop=True),
        "same_name": df[same_name].reset_index(drop=True),
        "excluded": df[~included].reset_index(drop=True),
    }


def _reuse_interpretation(key: tuple[str, str]) -> str:
    if key in TEAM_SOURCE_ERRORS:
        return "published generic outdated or wrong (team-confirmed)"
    if key in TEAM_BRAND_REUSE:
        return "brand-name reuse (team-confirmed)"
    if key in NOTED_SOURCE_ERRORS:
        return "published generic likely wrong (noted in workbook)"
    return "possible brand-name reuse (unconfirmed)"


def brand_name_reuse(pairs: pd.DataFrame) -> pd.DataFrame:
    """Brands whose current product contains a different drug from the published one.

    ``pairs`` is the full table from :func:`build_test_sets` (``'all'``). A
    brand is listed if
    - its pair is in the Indian name test set and the current composition
      (A-Z, or a team note for brands outside Kaggle) shares no ingredient
      with the published generic, or
    - the team listed it (:data:`TEAM_BRAND_REUSE`, :data:`TEAM_SOURCE_ERRORS`),
      in any set.
    ``interpretation`` says whether the case is team-confirmed reuse, a
    confirmed or noted source error, or still unconfirmed.
    """
    team = set(TEAM_BRAND_REUSE) | set(TEAM_SOURCE_ERRORS)
    rows = []
    for rd in pairs.to_dict("records"):
        in_test = rd["exclusion_reasons"] == ""
        for s in "ab":
            key = (rd["pair_id"], s)
            src = rd[f"generic_current_source_{s}"]
            auto = in_test and (src in ("az_current", "review_kaggle")
                                or (src == "team_note" and bool(rd[f"composition_conflict_{s}"])))
            if not (auto or key in team):
                continue
            rows.append({
                "pair_id": rd["pair_id"], "sheet": rd["sheet"], "side": s, "brand": rd[f"brand_{s}"],
                "published_generic": rd[f"generic_{s}"],
                # brands not found have no current product, only the published generic
                "current_composition": "" if rd[f"in_kaggle_{s}"] in NOT_FOUND else rd[f"generic_current_{s}"],
                "current_source": src,
                "az_example_product": "" if _blank(rd[f"kaggle_name_{s}"]) else rd[f"kaggle_name_{s}"],
                "az_all_compositions": "" if _blank(rd[f"kaggle_all_compositions_{s}"])
                else rd[f"kaggle_all_compositions_{s}"],
                "partner_brand": rd["brand_b" if s == "a" else "brand_a"],
                "in_name_test": in_test,
                "interpretation": _reuse_interpretation(key),
                "team_evidence": TEAM_BRAND_REUSE.get(key, TEAM_SOURCE_ERRORS.get(key, "")),
                "workbook_note": "" if _blank(rd["notes"]) else str(rd["notes"]),
            })
    return pd.DataFrame(rows).sort_values(["pair_id", "side"]).reset_index(drop=True)
