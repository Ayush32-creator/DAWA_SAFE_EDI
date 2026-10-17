"""Load the Indian LASA ground-truth workbook and match its brands to Kaggle.

Workflow
--------
1. :func:`load_ground_truth` reads the five source sheets (not 'All_Pairs',
   which lacks the Hospital ``use_for`` column) into one table with unified
   column names. Published values are never changed.
2. :class:`KaggleIndex` builds name keys for every A-Z product (and, as a
   secondary check, the mohneesh7 table).
3. :func:`match_brand` finds a brand: exact key match first, then fuzzy
   (rapidfuzz). Because LASA brands are by definition close to *other* brands,
   a fuzzy hit is only accepted as confident when the Kaggle composition agrees
   with the published generic; otherwise it is ``needs_review``.

Match status values (``in_kaggle_a/b``)
---------------------------------------
exact         normalised name key found in A-Z
generic_name  the "brand" is itself a generic name (e.g. Dopamine, Quinine) and
              Kaggle has products containing that ingredient
fuzzy         fuzzy score >= FUZZY_CONFIDENT, same first letter, and the
              Kaggle composition agrees with the published generic
needs_review  fuzzy candidate found but not confident (low score, or
              composition unknown/disagreeing): a person must check it
not_found     no candidate scoring >= FUZZY_MIN

The thresholds below are engineering choices for the matching step only;
they do not decide which pairs enter the test set.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

import pandas as pd
from rapidfuzz import fuzz, process

from dawasafe.data.normalize import (gt_generic_qualifier, key_alnum, key_nonum,
                                     parse_gt_generic, parse_kaggle_ingredient)
from dawasafe.utils import paths

FUZZY_CONFIDENT = 88   # rapidfuzz ratio (0-100) needed for a confident fuzzy match
FUZZY_MIN = 75         # below this, the brand is reported as not_found
FUZZY_TOP_K = 5        # fuzzy candidates examined per brand
INGREDIENT_MATCH = 90  # ratio for two ingredient names to count as the same
                       # (85 wrongly merged quinidine/quinine, itself a LASA pair)

SOURCE_SHEETS = ["Medindia_2016", "Wal_2010", "Paramathma_2015", "Hospital_List", "Lancet_2024"]


# ---------------------------------------------------------------- loading

def load_ground_truth(xlsx_path=paths.GT_XLSX) -> pd.DataFrame:
    """Read the five source sheets into one table (199 pairs expected).

    Sheet-specific columns are mapped to common names:
    class_a/b <- class_* (Wal, Lancet) or indication_* (Paramathma);
    manufacturer_a/b (Medindia); form_a/b, list_code, use_for (Hospital).
    Missing columns are left empty.
    """
    frames = []
    for sheet in SOURCE_SHEETS:
        df = pd.read_excel(xlsx_path, sheet_name=sheet, dtype=str)
        df = df.rename(columns={"indication_a": "class_a", "indication_b": "class_b"})
        df.insert(1, "sheet", sheet)
        frames.append(df)
    gt = pd.concat(frames, ignore_index=True)
    cols = ["pair_id", "sheet", "list_code", "brand_a", "generic_a", "class_a", "manufacturer_a", "form_a",
            "brand_b", "generic_b", "class_b", "manufacturer_b", "form_b", "confusion_type",
            "different_drug", "likely_us_brand", "use_for", "notes", "source"]
    for c in cols:
        if c not in gt.columns:
            gt[c] = pd.NA
    gt = gt[cols]
    for c in ("brand_a", "brand_b"):
        gt[c] = gt[c].str.strip()
    if not gt["pair_id"].is_unique:
        raise ValueError("pair_id is not unique across sheets")
    return gt


# ---------------------------------------------------------------- composition agreement

def canon_spelling(name: str) -> str:
    """Map British/Indian vs American drug spellings to one form, for comparison only.

    ph->f (cephalexin/cefalexin, sulphate/sulfate), y->i (amoxycillin),
    oe/ae->e (oestradiol/estradiol, haem/hem). Applied to both sides, so it
    never makes two genuinely different names equal unless they differ only
    in these spellings.
    """
    s = name.replace("ph", "f").replace("oe", "e").replace("ae", "e")
    return s.replace("y", "i")


def ingredient_same(a: str, b: str) -> bool:
    """Two ingredient names refer to the same substance (spelling-tolerant).

    True if fuzz.ratio >= INGREDIENT_MATCH, or every word of one name occurs
    in the other (salt/form words: 'olmesartan' vs 'olmesartan medoxomil',
    'amphotericin b' vs 'liposomal amphotericin b'). 'vitamin c' vs
    'vitamin d3' is False. Both names are first put in a common spelling
    (see :func:`canon_spelling`), so 'cephalexin' == 'cefalexin'.

    Also True when one side is a general category the sources publish
    ('Enzymes', 'Multivitamin', 'Antacid', 'Vitamins') and the other is a
    specific ingredient of that category (team decision 2026-10-17; see
    :data:`CATEGORY_MEMBERS`).
    """
    if not a or not b:
        return False
    if category_member(a, b) or category_member(b, a):
        return True
    a, b = canon_spelling(a), canon_spelling(b)
    if a == b or fuzz.ratio(a, b) >= INGREDIENT_MATCH:
        return True
    ta, tb = set(a.split()), set(b.split())
    return ta <= tb or tb <= ta


# General categories that the published sources use instead of ingredients, and
# regexes for the specific ingredients each one covers. A multivitamin product
# usually also carries minerals, so 'multivitamin' covers both.
_VITAMIN = (r"vitamin|\bvit\b|cobalamin|folic|folinic|niacin|nicotinamide|riboflavin|thiamin|"
            r"benfotiamine|pyridox|ascorb|calciferol|calcitriol|tocopher|retinol|carotene|biotin|"
            r"pantothen|phytonadione|menadione|inositol")
_MINERAL = (r"zinc|iron|ferrous|ferric|calcium|magnesium|selenium|chromium|copper|cupric|manganese|"
            r"iodine|iodide|phosph|molybdenum|boron|minerals?")
CATEGORY_MEMBERS = {
    "enzymes": r"enzyme|pancreatin|papain|pepsin|diastase|amylase|lipase|protease|bromelain|lactase|"
               r"trypsin|cellulase|serratiopeptidase|nattokinase",
    "antacid": r"antacid|alumin|\bal\b|magnesium (hydroxide|carbonate|trisilicate|oxide)|\bmg\b|"
               r"magaldrate|calcium carbonate|sodium bicarbonate|simethicone|dimethicone|hydrotalcite",
    "vitamins": _VITAMIN,
    "multivitamin": _VITAMIN + "|" + _MINERAL,
    "supplement": r"supplement|protein|amino acid|omega|" + _VITAMIN + "|" + _MINERAL,
}
# Categories whose members cannot be listed (any herb): never counted as a match
# or as a conflict; see :func:`uncheckable_generic`.
UNCHECKABLE_CATEGORIES = r"\b(ayurvedic|herbal|homoeopathic|homeopathic|unani)\b"
_CATEGORY_PATTERNS = {
    "enzymes": r"^(multi ?|digestive )?enzymes?$",
    "antacid": r"^antacids?$",
    "multivitamin": r"\bmulti ?vitamin(e|es|s)?\b",
    # plural 'vitamins ...' or 'vit ... complex': a vitamin group, not one vitamin
    "vitamins": r"^vitamins\b|^vit\b.*\bcomplex$|^vitamin b complex$",
    "supplement": r"\b(nutritional|protein|vitamin|dietary|food) supplement\b",
}


def ingredient_category(name: str) -> str:
    """The general category a published ingredient name stands for ('' if it is specific)."""
    for cat, pat in _CATEGORY_PATTERNS.items():
        if re.search(pat, name):
            return cat
    return ""


def uncheckable_generic(gt_ings: list[str]) -> bool:
    """True if the published generic is a category that cannot be checked ('Ayurvedic medicine')."""
    return any(re.search(UNCHECKABLE_CATEGORIES, g) for g in gt_ings)


def category_member(general: str, specific: str) -> bool:
    """True if ``general`` is a category (e.g. 'enzymes') and ``specific`` belongs to it."""
    cat = ingredient_category(general)
    return bool(cat) and re.search(CATEGORY_MEMBERS[cat], specific) is not None


def composition_agreement(gt_ings: list[str], kg_ings: list[str]) -> str:
    """Compare published generic ingredients with a Kaggle composition.

    Returns 'full' (same ingredient set), 'partial' (some overlap, e.g. a
    combination or A-Z's two-ingredient truncation), 'none' (no overlap) or
    'n/a' (no usable published generic).
    """
    if not gt_ings:
        return "n/a"
    if not kg_ings:
        return "none"
    gt_hit = sum(any(ingredient_same(g, k) for k in kg_ings) for g in gt_ings)
    kg_hit = sum(any(ingredient_same(k, g) for g in gt_ings) for k in kg_ings)
    if gt_hit == len(gt_ings) and kg_hit == len(kg_ings):
        return "full"
    if gt_hit > 0:
        return "partial"
    return "none"


_AGREE_RANK = {"full": 3, "partial": 2, "n/a": 1, "none": 0}


# ---------------------------------------------------------------- Kaggle index

@dataclass
class KaggleIndex:
    """Name keys and compositions for every product of a Kaggle table.

    ``products`` has columns: name, key_alnum, key_nonum, ingredients (tuple),
    discontinued (bool).
    """
    products: pd.DataFrame
    by_alnum: dict = field(init=False)
    by_nonum: dict = field(init=False)
    nonum_keys: list = field(init=False)

    def __post_init__(self):
        p = self.products
        self.by_alnum = p.groupby("key_alnum").indices
        self.by_nonum = p.groupby("key_nonum").indices
        self.nonum_keys = [k for k in self.by_nonum if k]

    @classmethod
    def from_az(cls) -> "KaggleIndex":
        az = pd.read_csv(paths.AZ_CSV, usecols=["name", "Is_discontinued",
                                                "short_composition1", "short_composition2"])
        ings = [tuple(sorted({parse_kaggle_ingredient(x) for x in (c1, c2) if isinstance(x, str) and x.strip()}))
                for c1, c2 in zip(az.short_composition1, az.short_composition2)]
        return cls(pd.DataFrame({"name": az["name"], "key_alnum": az["name"].map(key_alnum),
                                 "key_nonum": az["name"].map(key_nonum), "ingredients": ings,
                                 "discontinued": az["Is_discontinued"].astype(bool)}))

    @classmethod
    def from_imd(cls) -> "KaggleIndex":
        imd = pd.read_csv(paths.IMD_CSV, usecols=["product_name", "salt_composition"]).drop_duplicates()
        ings = [tuple(sorted({parse_kaggle_ingredient(x) for x in str(s).split("+") if x.strip()}))
                for s in imd.salt_composition]
        return cls(pd.DataFrame({"name": imd["product_name"].values,
                                 "key_alnum": imd["product_name"].map(key_alnum).values,
                                 "key_nonum": imd["product_name"].map(key_nonum).values,
                                 "ingredients": ings, "discontinued": False}))

    def rows_for(self, idx) -> pd.DataFrame:
        return self.products.iloc[list(idx)]


# ---------------------------------------------------------------- matching

def _best_group(rows: pd.DataFrame, gt_ings: list[str]) -> dict:
    """Among products sharing a key, pick the composition that best fits the generic.

    Ties are broken by how many products have that composition. Returns the
    chosen composition and summary fields.
    """
    counts = Counter(rows["ingredients"])
    scored = sorted(counts.items(),
                    key=lambda kv: (_AGREE_RANK[composition_agreement(gt_ings, list(kv[0]))], kv[1]),
                    reverse=True)
    best_ings, _ = scored[0]
    grp = rows[rows["ingredients"] == best_ings]
    live = grp[~grp["discontinued"]]
    example = (live if len(live) else grp)["name"].iloc[0]
    return {
        "kaggle_name": example,
        "kaggle_composition": " + ".join(best_ings),
        "composition_agreement": composition_agreement(gt_ings, list(best_ings)),
        "n_kaggle_products": len(rows),
        "n_kaggle_compositions": len(counts),
        "kaggle_all_compositions": "; ".join(" + ".join(k) for k, _ in counts.most_common(5)),
        "kaggle_all_discontinued": bool(grp["discontinued"].all()),
    }


def match_brand(brand: str, generic, index: KaggleIndex) -> dict:
    """Match one ground-truth brand to a Kaggle table. See module docstring for statuses."""
    gt_ings = parse_gt_generic(generic)
    ka, kn = key_alnum(brand), key_nonum(brand)
    base = {"match_key": kn, "match_score": pd.NA, "kaggle_name": "", "kaggle_composition": "",
            "composition_agreement": "", "n_kaggle_products": 0, "n_kaggle_compositions": 0,
            "kaggle_all_compositions": "", "kaggle_all_discontinued": pd.NA, "fuzzy_candidates": ""}

    # 1. exact: alnum key first (keeps 'ac2', 'doxy1'), then the number-free key
    for key, table in ((ka, index.by_alnum), (kn, index.by_nonum)):
        if key and key in table:
            return {**base, **_best_group(index.rows_for(table[key]), gt_ings),
                    "status": "exact", "match_key": key, "match_score": 100.0}

    # 2. the "brand" is a generic name: look for products containing it
    if len(gt_ings) == 1 and kn == gt_ings[0].replace(" ", "").replace("-", ""):
        target = set(gt_ings[0].split())
        hits = [i for i, ings in enumerate(index.products["ingredients"])
                if any(target <= set(k.split()) for k in ings)]  # exact words only
        if hits:
            return {**base, **_best_group(index.rows_for(hits), gt_ings),
                    "status": "generic_name", "match_score": 100.0}

    # 3. fuzzy on the number-free key
    if not kn:
        return {**base, "status": "not_found"}
    cands = process.extract(kn, index.nonum_keys, scorer=fuzz.ratio, limit=FUZZY_TOP_K,
                            score_cutoff=FUZZY_MIN)
    if not cands:
        return {**base, "status": "not_found"}
    options = []
    for cand_key, score, _ in cands:
        info = _best_group(index.rows_for(index.by_nonum[cand_key]), gt_ings)
        options.append((_AGREE_RANK[info["composition_agreement"]], score, cand_key, info))
    # prefer composition agreement, then string score
    options.sort(key=lambda o: (o[0] >= 2, o[1], o[0]), reverse=True)
    rank, score, cand_key, info = options[0]
    confident = (score >= FUZZY_CONFIDENT and cand_key[:1] == kn[:1]
                 and info["composition_agreement"] in ("full", "partial"))
    return {**base, **info, "status": "fuzzy" if confident else "needs_review",
            "match_key": cand_key, "match_score": round(float(score), 1),
            "fuzzy_candidates": "; ".join(f"{k} ({s:.0f})" for k, s, _ in cands)}


def verify_generic(generic, match: dict) -> tuple[str, str]:
    """Fill generic_verified for '(verify)'/'(likely)' generics.

    Returns (generic_verified, generic_verify_status). Status values:
    confirmed      '(likely)' generic agrees with the Kaggle composition
    conflict       '(likely)' generic disagrees with the Kaggle composition
    from_kaggle    '(verify)' generic filled from the single Kaggle composition
    ambiguous      the matched name has several compositions in Kaggle
    unverified     no confident Kaggle match
    ''             generic was not marked '(verify)'/'(likely)'
    """
    q = gt_generic_qualifier(generic)
    if not q:
        return "", ""
    if match["status"] not in ("exact", "fuzzy", "generic_name") or not match["kaggle_composition"]:
        return "", "unverified"
    comp = match["kaggle_composition"]
    if q == "likely":
        return comp, "confirmed" if match["composition_agreement"] in ("full", "partial") else "conflict"
    return comp, "ambiguous" if match["n_kaggle_compositions"] > 1 else "from_kaggle"


def match_ground_truth(gt: pd.DataFrame, az: KaggleIndex, imd: KaggleIndex) -> pd.DataFrame:
    """Add Kaggle match columns for both brands of every ground-truth pair."""
    out = gt.copy()
    for side in ("a", "b"):
        recs = []
        for brand, generic in zip(gt[f"brand_{side}"], gt[f"generic_{side}"]):
            m = match_brand(brand, generic, az)
            gv, gvs = verify_generic(generic, m)
            mi = match_brand(brand, generic, imd)
            recs.append({
                f"in_kaggle_{side}": m["status"],
                f"kaggle_name_{side}": m["kaggle_name"],
                f"kaggle_composition_{side}": m["kaggle_composition"],
                f"composition_agreement_{side}": m["composition_agreement"],
                # name found but the Kaggle product contains a different drug
                f"composition_conflict_{side}": m["status"] in ("exact", "generic_name")
                                                and m["composition_agreement"] == "none",
                f"match_score_{side}": m["match_score"],
                f"match_key_{side}": m["match_key"],
                f"n_kaggle_compositions_{side}": m["n_kaggle_compositions"],
                f"kaggle_all_compositions_{side}": m["kaggle_all_compositions"],
                f"kaggle_all_discontinued_{side}": m["kaggle_all_discontinued"],
                f"fuzzy_candidates_{side}": m["fuzzy_candidates"],
                f"generic_verified_{side}": gv,
                f"generic_verify_status_{side}": gvs,
                f"in_imd_{side}": mi["status"] if mi["status"] == "exact" else "no",
                f"imd_composition_{side}": mi["kaggle_composition"] if mi["status"] == "exact" else "",
            })
        out = pd.concat([out, pd.DataFrame(recs, index=out.index)], axis=1)
    return out
