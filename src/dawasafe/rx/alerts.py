"""LASA alerts and context for a checked prescription (Phase 5c).

For every matched medicine:
- partners: confusable catalogue brands from the Phase 4 audit scores, kept if the
  score is >= ALERT_MIN (the strict cut-off the team leads with), top MAX_PARTNERS by
  risk (confusability x danger), with their danger tier; plus other variants of the
  same brand that contain different drugs (brand extensions);
- same-name warning: the brand name is used by different companies for unrelated drugs;
- context: for each partner, how likely the *written* brand was intended, from
  strength, dosage form and co-prescribed classes (see ``context_likelihood``).

The output is decision support only. Every alert says "confirm with your doctor or
pharmacist", and nothing recommends switching, stopping or substituting a medicine.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import pandas as pd

ALERT_MIN = 0.9
MAX_PARTNERS = 5
DISCLAIMER = ("Decision support only, not medical advice. A flagged name is a possible mix-up, not an error. "
              "Please confirm with your doctor or pharmacist before taking or dispensing the medicine; do not "
              "stop or change any medicine on your own.")

# context weights (log-odds); fixed heuristics, documented, not tuned on any test set
PRIOR_WRITTEN = 1.0        # the printed name is the best single clue
W_STRENGTH = 2.0           # printed strength exists for only one of the two brands
W_FORM = 1.0               # printed dosage form exists for only one of the two brands
W_CLASS = 0.5              # per co-prescribed medicine sharing a therapeutic class with one side only


COARSE_FORM = {"oral suspension": "suspension", "suspension": "suspension", "dry syrup": "syrup", "syrup": "syrup",
               "soft gelatin capsule": "capsule", "capsule": "capsule", "tablet": "tablet", "injection": "injection",
               "infusion": "injection", "drop": "drops", "oral drops": "drops", "eye drop": "eye drops",
               "ear drop": "ear drops", "nasal drops": "nasal", "nasal spray": "nasal", "cream": "cream",
               "gel": "gel", "ointment": "ointment", "lotion": "lotion", "solution": "solution",
               "oral solution": "solution"}


def coarse_form(form: str) -> str:
    """Printed and catalogue dosage forms on one coarse scale ('oral suspension' -> 'suspension')."""
    f = str(form or "").lower().strip()
    return COARSE_FORM.get(f, f)


def norm_strength(s: str) -> str:
    """'40 mg' / '40mg' / '40MG' -> '40mg'; '' if none."""
    return re.sub(r"\s+", "", str(s or "")).lower()


@dataclass
class Partner:
    stem: str
    variant: str
    display: str
    composition: str
    therapeutic_class: str
    confusability: float
    tier: str
    kind: str                  # 'similar name' | 'brand extension' | 'published LASA pair'
    likelihood_written: float = math.nan
    reasons: list = field(default_factory=list)


def context_likelihood(written: dict, partner: dict, strength: str, form: str, co_classes: list[str]) -> tuple[float, list[str]]:
    """P(written brand intended | context) against one partner, with plain-language reasons.

    ``written``/``partner`` have 'display', 'strengths' (set), 'forms' (set), 'class'.
    """
    z, why = PRIOR_WRITTEN, [f"The prescription reads '{written['display']}'."]
    s = norm_strength(strength)
    if s:
        in_w, in_p = s in written["strengths"], s in partner["strengths"]
        if in_w and not in_p:
            z += W_STRENGTH
            why.append(f"{strength} exists for {written['display']} but not for {partner['display']}.")
        elif in_p and not in_w:
            z -= W_STRENGTH
            why.append(f"{strength} exists for {partner['display']} but not for {written['display']}.")
    form = coarse_form(form)
    if form:
        in_w, in_p = form in written["forms"], form in partner["forms"]
        if in_w and not in_p:
            z += W_FORM
            why.append(f"{written['display']} is available as {form}; {partner['display']} is not.")
        elif in_p and not in_w:
            z -= W_FORM
            why.append(f"{partner['display']} is available as {form}; {written['display']} is not.")
    cw = sum(c == written["class"] for c in co_classes if c) if written["class"] else 0
    cp = sum(c == partner["class"] for c in co_classes if c) if partner["class"] else 0
    if written["class"] != partner["class"] and (cw or cp):
        z += W_CLASS * (cw - cp)
        if cw > cp:
            why.append(f"Other medicines on the prescription are also {written['class'].lower()} drugs.")
        elif cp > cw:
            why.append(f"Other medicines on the prescription are {partner['class'].lower()} drugs, like "
                       f"{partner['display']}.")
    return 1.0 / (1.0 + math.exp(-z)), why


class AlertIndex:
    """Offline lookup tables for alerts (built by scripts/phase5_build_alert_index.py)."""

    def __init__(self, partners: pd.DataFrame, info: pd.DataFrame, same_name: set, known: dict | None = None):
        self.partners = partners.groupby("stem")
        self.partner_stems = set(partners["stem"])
        self.info = info.set_index("stem")
        self.same_name = same_name
        self.known = known or {}           # stem -> [(partner stem, published pair id)]

    def stem_info(self, stem: str) -> dict:
        r = self.info.loc[stem] if stem in self.info.index else None
        if r is None:
            return {"display": stem, "strengths": set(), "forms": set(), "class": "", "composition": "", "use": ""}
        return {"display": r["display"], "strengths": set(filter(None, str(r["strengths"]).split("|"))),
                "forms": set(filter(None, str(r["forms"]).split("|"))),
                "class": r["therapeutic_class"] or "", "composition": r["composition"] or "",
                "use": r["primary_use"] or ""}

    def alerts_for(self, stem: str, variant: str, strength: str, form: str, co_classes: list[str],
                   use_known: bool = True) -> list[Partner]:
        out, seen = [], set()
        w = self.stem_info(stem)
        if stem in self.partner_stems:
            g = self.partners.get_group(stem)
            g = g[(g["variant"] == "") | (g["variant"] == variant)]
            for r in g.itertuples(index=False):
                key = (r.partner, r.partner_variant)
                if key in seen or (r.partner == stem and r.partner_variant == variant):
                    continue
                seen.add(key)
                out.append(Partner(stem=r.partner, variant=r.partner_variant, display=r.partner_display,
                                   composition=r.partner_composition, therapeutic_class=r.partner_class,
                                   confusability=float(r.confusability), tier=r.tier, kind=r.kind))
        if use_known:
            for ps, pid in self.known.get(stem, []):
                if ps and ps != stem and not any(k[0] == ps for k in seen):
                    seen.add((ps, ""))
                    pi = self.stem_info(ps)
                    out.append(Partner(stem=ps, variant="", display=pi["display"], composition=pi["composition"],
                                       therapeutic_class=pi["class"], confusability=math.nan, tier="",
                                       kind=f"published LASA pair ({pid})"))
        for p in out:
            p.likelihood_written, p.reasons = context_likelihood(w, self.stem_info(p.stem), strength, form, co_classes)
        return out


def load_alert_index(processed_dir) -> AlertIndex:
    """Load the tables written by scripts/phase5_build_alert_index.py."""
    import json
    from pathlib import Path
    d = Path(processed_dir)
    partners = pd.read_parquet(d / "rx_alert_partners.parquet")
    info = pd.read_parquet(d / "rx_stem_info.parquet")
    same = {tuple(x) for x in json.loads((d / "rx_same_name.json").read_text(encoding="utf-8"))}
    known = {k: [tuple(x) for x in v] for k, v in json.loads((d / "rx_known_pairs.json").read_text(encoding="utf-8")).items()}
    return AlertIndex(partners, info, same, known)
