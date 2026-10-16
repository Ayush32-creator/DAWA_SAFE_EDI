"""Phase 2 cleaning: build the clean brand table and the stem-level table.

brands_clean (one row per A-Z product, nothing dropped, problems flagged):
    id, name, manufacturer, price, pack_size_label, is_discontinued
    stem, stem_display, variant, strength, form        (brand_parser.parse_name)
    ingredients, base_ingredients, doses, n_ingredients (composition.composition_keys)
    composition_source   'az' | 'imd_full' (A-Z truncated to 2 ingredients, full list
                         taken from mohneesh7 for the same product name)
    therapeutic_class, chemical_class, action_class, habit_forming, primary_use
                         (250k table, joined on the normalised product name)
    sub_category         (mohneesh7, joined on the normalised product name)
    is_exact_duplicate   same values in every A-Z column except id (first copy False)
    is_junk              no usable stem (no letters at all)
    name_multi_composition  the same product name has more than one ingredient set

stems (one row per stem; the unit for blocking and similarity):
    stem, stem_display (most common), n_products, n_live_products, n_variants,
    variants, n_compositions, top_compositions, n_manufacturers,
    therapeutic_classes, all_discontinued
"""
from __future__ import annotations

import pandas as pd

from dawasafe.data.brand_parser import parse_name
from dawasafe.data.composition import composition_keys, parse_parts, split_imd
from dawasafe.utils import paths


def norm_product_name(s: pd.Series) -> pd.Series:
    """Lowercase and collapse whitespace; the join key between the three tables."""
    return s.astype(str).str.lower().str.replace(r"\s+", " ", regex=True).str.strip()


def _load_classes() -> pd.DataFrame:
    """250k table reduced to one row per normalised name (first non-null value per column)."""
    cols = ["name", "Therapeutic Class", "Chemical Class", "Action Class", "Habit Forming", "use0"]
    m = pd.read_csv(paths.MED250K_CSV, usecols=cols)
    m["key"] = norm_product_name(m.pop("name"))
    m = m.groupby("key", sort=False).first()
    return m.rename(columns={"Therapeutic Class": "therapeutic_class", "Chemical Class": "chemical_class",
                             "Action Class": "action_class", "Habit Forming": "habit_forming",
                             "use0": "primary_use"})


def _load_imd() -> pd.DataFrame:
    """mohneesh7 reduced to one row per normalised name: sub_category and full composition."""
    imd = pd.read_csv(paths.IMD_CSV, usecols=["product_name", "salt_composition", "sub_category"])
    imd = imd.drop_duplicates()
    imd["key"] = norm_product_name(imd.pop("product_name"))
    imd = imd.groupby("key", sort=False).first()
    imd["imd_pairs"] = imd["salt_composition"].map(split_imd)
    return imd[["sub_category", "imd_pairs"]]


def build_brands_clean() -> pd.DataFrame:
    """Build the product-level clean table (see module docstring)."""
    az = pd.read_csv(paths.AZ_CSV)
    az = az.rename(columns={"price(₹)": "price", "Is_discontinued": "is_discontinued",
                            "manufacturer_name": "manufacturer"})
    key = norm_product_name(az["name"])

    parsed = pd.DataFrame([parse_name(n) for n in az["name"]])

    pairs = [parse_parts([a, b]) for a, b in zip(az["short_composition1"], az["short_composition2"])]
    imd = _load_imd()
    imd_pairs = key.map(imd["imd_pairs"])
    source = []
    for i, (p, ip) in enumerate(zip(pairs, imd_pairs)):
        # use mohneesh7 only when it extends A-Z's (possibly truncated) list
        if isinstance(ip, list) and len(ip) > len(p) and {x for x, _ in p} <= {x for x, _ in ip}:
            pairs[i] = ip
            source.append("imd_full")
        else:
            source.append("az")
    comp = pd.DataFrame([composition_keys(p) for p in pairs])

    classes = _load_classes()
    out = pd.concat([
        az[["id", "name", "manufacturer", "price", "pack_size_label", "is_discontinued"]].reset_index(drop=True),
        parsed, comp,
    ], axis=1)
    out["composition_source"] = source
    for c in classes.columns:
        out[c] = key.map(classes[c]).values
    out["sub_category"] = key.map(imd["sub_category"]).values

    dup_cols = [c for c in az.columns if c != "id"]
    out["is_exact_duplicate"] = az.duplicated(subset=dup_cols, keep="first").values
    out["is_junk"] = ~out["stem"].str.contains(r"[a-z]", regex=True)
    n_comp = out.assign(key=key.values).groupby("key")["ingredients"].transform("nunique")
    out["name_multi_composition"] = (n_comp > 1).values

    for c in ("manufacturer", "variant", "form", "composition_source", "therapeutic_class",
              "chemical_class", "action_class", "habit_forming", "primary_use", "sub_category"):
        out[c] = out[c].astype("category")
    out["price"] = out["price"].astype("float32")
    out["n_ingredients"] = out["n_ingredients"].astype("int8")
    return out


def _join_top(df: pd.DataFrame, col: str, k: int | None = None) -> pd.Series:
    """Per stem, join the distinct values of ``col`` (most frequent first) with ' | '.

    Vectorised (sort + drop_duplicates) because a per-group Python function is
    far too slow for ~130k stems.
    """
    vc = (df[df[col].astype(str) != ""].groupby(["stem", col], observed=True).size()
          .rename("n").reset_index().sort_values(["stem", "n", col], ascending=[True, False, True]))
    if k is not None:
        vc = vc.groupby("stem", sort=False).head(k)
    return vc.groupby("stem", sort=True)[col].agg(lambda s: " | ".join(map(str, s)))


def build_stems(brands: pd.DataFrame) -> pd.DataFrame:
    """Aggregate usable products (not junk, not exact duplicates) to one row per stem."""
    b = brands.loc[~brands["is_junk"] & ~brands["is_exact_duplicate"],
                   ["stem", "stem_display", "variant", "ingredients", "manufacturer",
                    "therapeutic_class", "is_discontinued"]].copy()
    for c in ("variant", "therapeutic_class", "manufacturer"):
        b[c] = b[c].astype(str).replace("nan", "")
    g = b.groupby("stem", sort=True)
    display = (b.groupby(["stem", "stem_display"]).size().rename("n").reset_index()
               .sort_values(["stem", "n"], ascending=[True, False]).drop_duplicates("stem")
               .set_index("stem")["stem_display"])
    stems = pd.DataFrame({
        "stem_display": display,
        "n_products": g.size(),
        "n_live_products": (~b["is_discontinued"]).groupby(b["stem"]).sum(),
        "n_variants": g["variant"].nunique(),
        "n_compositions": g["ingredients"].nunique(),
        "n_manufacturers": g["manufacturer"].nunique(),
    })
    stems["variants"] = _join_top(b, "variant")
    stems["top_compositions"] = _join_top(b, "ingredients", k=5)
    stems["therapeutic_classes"] = _join_top(b, "therapeutic_class")
    stems = stems.fillna({"variants": "", "top_compositions": "", "therapeutic_classes": ""})
    stems["all_discontinued"] = stems["n_live_products"] == 0
    return stems.reset_index().rename(columns={"index": "stem"})
