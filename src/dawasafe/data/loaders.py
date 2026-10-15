"""Loaders for the raw Kaggle tables.

The loaders only read the files and apply memory-saving dtypes. They do not
clean anything; cleaning is Phase 2. Column names are kept exactly as they
appear in the source files.
"""
from __future__ import annotations

import pandas as pd

from dawasafe.utils import paths


def load_az(usecols: list[str] | None = None) -> pd.DataFrame:
    """Load the A-Z Medicine Dataset of India (main brand table, about 250k rows).

    Columns: id, name, price(₹), Is_discontinued, manufacturer_name, type,
    pack_size_label, short_composition1, short_composition2.
    """
    df = pd.read_csv(paths.AZ_CSV, usecols=usecols, low_memory=False)
    for col in ("manufacturer_name", "type"):
        if col in df.columns:
            df[col] = df[col].astype("category")
    return df


def load_med250k(usecols: list[str] | None = None) -> pd.DataFrame:
    """Load '250k Medicines: Usage, Side Effects and Substitutes'.

    Wide format: substitute0-4, sideEffect0-41, use0-4, plus Chemical Class,
    Habit Forming, Therapeutic Class and Action Class. Names are lowercase.
    """
    df = pd.read_csv(paths.MED250K_CSV, usecols=usecols, low_memory=False)
    for col in ("Chemical Class", "Habit Forming", "Therapeutic Class", "Action Class"):
        if col in df.columns:
            df[col] = df[col].astype("category")
    return df


def load_imd(usecols: list[str] | None = None) -> pd.DataFrame:
    """Load 'Indian Medicine Data' (mohneesh7).

    Columns: sub_category, product_name, salt_composition, product_price
    (a string such as '₹133.93'), product_manufactured, medicine_desc,
    side_effects, drug_interactions (a JSON string).
    By default the long free-text columns are skipped to save memory.
    """
    if usecols is None:
        usecols = ["sub_category", "product_name", "salt_composition",
                   "product_price", "product_manufactured"]
    df = pd.read_csv(paths.IMD_CSV, usecols=usecols, low_memory=False)
    for col in ("sub_category", "product_manufactured"):
        if col in df.columns:
            df[col] = df[col].astype("category")
    return df
