"""Plain-English reasons for a confusability score (Phase 7 app, regulator mode and alerts).

The audit scorer is a LightGBM model; ``LGBMClassifier.predict(X, pred_contrib=True)`` gives
exact SHAP values (TreeSHAP, in log-odds) per feature plus a bias term. The 32 features are
summed into the five Phase 3 groups (spelling, sound, Indian accent, handwriting, variant).
Groups that push the score up become reasons, each backed by a concrete fact computed
directly from the two names (shared first letters, same sound code, ...), so a reason never
states something the names do not show. Exception: for two variants of one brand the
"Same brand" fact is always listed, because the model (trained mostly on ISMP pairs) scores
brand extensions *down*, yet the shared brand name is what makes them risky to mix up.
"""
from __future__ import annotations

import jellyfish
import pandas as pd

from dawasafe.features.indian import indian_normalize
from dawasafe.features.pairwise import HANDWRITING, INDIAN, SOUND, SPELLING, VARIANT

GROUPS = {"spelling": SPELLING, "sound": SOUND, "indian": INDIAN, "handwriting": HANDWRITING, "variant": VARIANT}
MIN_CONTRIB = 0.05     # log-odds; smaller group contributions are not shown as reasons


def group_contributions(model, X: pd.DataFrame) -> pd.DataFrame:
    """SHAP contribution per feature group (rows = pairs, log-odds)."""
    c = model.predict(X, pred_contrib=True)[:, :-1]          # last column is the bias
    cols = list(X.columns)
    return pd.DataFrame({g: c[:, [cols.index(f) for f in fs if f in cols]].sum(axis=1) for g, fs in GROUPS.items()},
                        index=X.index)


def _shared_prefix(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def name_facts(a: str, b: str, feats: pd.Series | None = None) -> dict[str, str]:
    """One concrete fact per group for names ``a`` and ``b`` ('' if the group has nothing to show).

    ``feats`` (the pair's feature row) supplies the handwriting similarity and the variant flags.
    """
    feats = feats if feats is not None else pd.Series(dtype=float)
    a, b = a.lower(), b.lower()
    pre, suf = _shared_prefix(a, b), _shared_prefix(a[::-1], b[::-1])
    if pre + suf > min(len(a), len(b)):        # one name contains the other: report the shared start only
        suf = 0
    spelling = []
    if pre >= 2:
        spelling.append(f"both start with '{a[:pre].strip()}'")
    if suf >= 2:
        spelling.append(f"both end with '{a[-suf:]}'")
    if not spelling and abs(len(a) - len(b)) <= 1:
        spelling.append("similar length and many letters in common")
    sound = ""
    if jellyfish.metaphone(a) == jellyfish.metaphone(b):
        sound = "they sound the same in English (same Metaphone code)"
    elif jellyfish.soundex(a) == jellyfish.soundex(b):
        sound = "they have the same Soundex sound code"
    ia, ib = indian_normalize(a), indian_normalize(b)
    indian = f"in Indian English pronunciation both become '{ia}'" if ia == ib and a != b else ""
    same_stem = feats.get("same_stem", 0) == 1
    hw = float(feats.get("hw", float("nan")))
    # hw is computed on the stems; for two variants of one brand it only restates that the stem is shared
    handwriting = (f"high handwriting similarity ({hw:.2f}), counting easily confused letters such as rn/m, "
                   f"cl/d, a/o as near-matches" if hw == hw and hw >= 0.7 and not same_stem else "")
    variant = ("same brand name with a different suffix (brand extension)"
               if same_stem or feats.get("suffix_extension", 0) == 1 else "")
    return {"spelling": "; ".join(spelling), "sound": sound, "indian": indian, "handwriting": handwriting,
            "variant": variant}


def reasons(a: str, b: str, contrib: pd.Series, feats: pd.Series | None = None, top: int = 3) -> list[str]:
    """Up to ``top`` plain-English reasons why names ``a`` and ``b`` were scored as confusable."""
    facts = name_facts(a, b, feats)
    label = {"spelling": "Look-alike spelling", "sound": "Sound-alike", "indian": "Indian pronunciation",
             "handwriting": "Handwriting look-alike", "variant": "Brand extension"}
    out = []
    for g, v in contrib.sort_values(ascending=False).items():
        if v < MIN_CONTRIB or len(out) >= top:
            break
        if facts[g] and g != "variant":
            out.append(f"{label[g]}: {facts[g]}.")
    if facts["variant"]:       # a fact about the names, shown whatever its SHAP sign (the model scores it down)
        out.append(f"Same brand: {facts['variant']}.")
    return out or ["No single strong reason; the score combines several weak similarities."]


def contributions_and_reasons(model, X: pd.DataFrame, names_a, names_b, top: int = 3) -> list[list[str]]:
    """Reasons for every row of ``X`` (aligned with ``names_a``/``names_b``)."""
    gc = group_contributions(model, X)
    return [reasons(a, b, gc.iloc[i], X.iloc[i], top) for i, (a, b) in enumerate(zip(names_a, names_b))]
