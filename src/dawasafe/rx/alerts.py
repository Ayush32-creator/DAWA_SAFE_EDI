"""LASA alerts and context for a checked prescription (Phase 5c).

Three alert types for every matched medicine (team decisions 2026-10-18 and 2026-10-20):
- **Known confusion**: the brand and partner form a published pair, from the verified
  Indian ground truth (both brands in A-Z) or the ISMP list (both names A-Z brands with
  different compositions). Always shown, prominently.
- **Possible confusion** (model): partners from the Phase 4 audit scores
  (>= ``model_alert_min``) and brand extensions with different drugs, kept only if their
  tier is in ``possible_tiers`` (Critical), at most ``max_possible_per_medicine`` by risk,
  with softer wording.
- **Brand extension**: other products sold under the same brand name with a different suffix
  *and* different ingredients (Pan vs Pan-D); up to ``max_extension_siblings``, the most
  common first. Siblings that differ only in strength or pack are not shown.
  To limit alert fatigue (team decision 2026-10-21) a brand extension is a soft **note**
  ("Check the suffix", no risk tier, not counted as a warning) unless it is *escalated* to a
  full warning (``extension_escalation``): one of the two products contains a high-alert
  medicine the other does not, or the two are in different therapeutic classes.
The policy lives in config/rx_alerts.json and is not tuned on the synthetic test pages.
``policy="all"`` returns every partner in the index (the policy before this split), for
the before/after comparison.

Other outputs:
- variant resolution (``resolve_variant``): a printed suffix is matched to the catalogue unit
  ignoring release-type codes ("Pan D" -> catalogue "Pan-D Capsule PR", variant "d pr"); if
  no unit matches, the brand is reported as not found exactly, with the closest units, and no
  composition is guessed;
- same-name warning: the brand name is used by different companies for unrelated drugs;
- dose note: a partner with the *same* ingredients (Medzol / Midzol, both midazolam) is described
  as "same drug, different strength (1 mg vs 5/10 mg)", plus a high-alert sentence when the drug
  is high-alert (the danger rule makes such pairs Critical: a strength mix-up can cause serious harm);
- context: for each partner, how likely the *written* brand was intended, from strength,
  dosage form and co-prescribed classes (``context_likelihood``); a tie (exactly 0.5) is
  shown as "Uncertain" (``verdict``).

The output is decision support only. Every alert says "confirm with your doctor or
pharmacist", and nothing recommends switching, stopping or substituting a medicine.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz

from dawasafe.data.brand_parser import RELEASE_SUFFIXES
from dawasafe.utils import paths

CONFIG = paths.ROOT / "config" / "rx_alerts.json"
MAX_PARTNERS = 5           # partners per brand kept in the precomputed index
DISCLAIMER = ("Decision support only, not medical advice. A flagged name is a possible mix-up, not an error. "
              "Please confirm with your doctor or pharmacist before taking or dispensing the medicine; do not "
              "stop or change any medicine on your own.")
KNOWN, POSSIBLE, EXTENSION = "known confusion", "possible confusion", "brand extension"
EXACT, RESOLVED, NOT_FOUND = "exact", "resolved", "not found"

# context weights (log-odds); fixed heuristics, documented, not tuned on any test set
PRIOR_WRITTEN = 1.0        # the printed name is the best single clue
W_STRENGTH = 2.0           # printed strength exists for only one of the two brands
W_FORM = 1.0               # printed dosage form exists for only one of the two brands
W_CLASS = 0.5              # per co-prescribed medicine sharing a therapeutic class with one side only


def load_config(path: Path = CONFIG) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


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
    kind: str                  # 'similar name' | 'brand extension' | 'published LASA pair (<id>)'
    alert_type: str = POSSIBLE  # KNOWN | POSSIBLE | EXTENSION
    use: str = ""
    likelihood_written: float = math.nan
    reasons: list = field(default_factory=list)
    note: bool = False         # brand extension shown as a soft "Check the suffix" note, not a warning
    escalation: str = ""       # why a brand extension is a full warning ('' for a note)
    different_company: bool = False  # same stem, different main manufacturers: shown as "Similar name,
                                     # different company" (wording only; escalation logic unchanged)
    dose_note: str = ""        # same ingredients, different strength (see ``dose_note``)

    @property
    def is_warning(self) -> bool:
        """Counted in "medicines with a warning"; soft extension notes are not."""
        return not self.note

    @property
    def verdict(self) -> str:
        return verdict(self.likelihood_written, self.display)

    def message(self, written: str, written_composition: str = "") -> str:
        """Plain-language alert text (decision support wording).

        ``written_composition`` (optional) lets a possible confusion with the *same* ingredients
        (a different strength or product, e.g. Medzol / Midzol, both midazolam) say so instead of
        calling it a different medicine.
        """
        if self.alert_type == EXTENSION and self.note and self.different_company:
            return (f"A medicine with a similar name, {self.display}, is made by a different company and contains "
                    f"{self.composition}. Check that the name and manufacturer on your strip match your "
                    f"prescription; if they do not, confirm with your doctor or pharmacist.")
        if self.alert_type == EXTENSION and self.note:
            return (f"Check the suffix: {written} is also sold as {self.display} ({self.composition}). The letters "
                    f"after the name change what the medicine contains. Check that the name on your strip matches "
                    f"your prescription; if it does not, confirm with your doctor or pharmacist.")
        if self.alert_type == EXTENSION and self.different_company:
            return (f"{written} has a similar-named product from a different company, {self.display} "
                    f"({self.composition}). {self.escalation} Check that the name and the manufacturer on your "
                    f"strip match your prescription, and confirm with your doctor or pharmacist if they do not.")
        if self.alert_type == EXTENSION:
            return (f"{written} has a similar-named product {self.display} ({self.composition}). {self.escalation} "
                    f"The letters after the name change the medicine. Check that the suffix on your strip matches "
                    f"your prescription, and confirm with your doctor or pharmacist if it does not.")
        if self.alert_type == KNOWN:
            return (f"Known confusion: {written} and {self.display} are a published look-alike/sound-alike pair "
                    f"and differ in what they contain. Please confirm with your doctor or pharmacist which one "
                    f"was intended.")
        same = bool(written_composition) and written_composition == self.composition
        if same and self.dose_note:
            return (f"Possible confusion: {written} looks or sounds similar to {self.display} ({self.composition}). "
                    f"{self.dose_note} This is a model estimate, not a known error; if in doubt, confirm with "
                    f"your doctor or pharmacist.")
        what = ("which contains the same ingredient, possibly at a different strength" if same
                else "a different medicine")
        return (f"Possible confusion: {written} looks or sounds similar to {self.display} ({self.composition}), "
                f"{what}. This is a model estimate, not a known error; if in doubt, confirm with "
                f"your doctor or pharmacist.")


def fmt_strengths(strengths) -> str:
    """{'5mg', '10mg'} -> '5/10 mg'; mixed units -> '5 mg/10 ml'; at most 4 values, smallest first."""
    parsed = []
    for x in strengths:
        m = re.fullmatch(r"(\d+(?:\.\d+)?)(\D.*)", str(x))
        if m:
            parsed.append((float(m.group(1)), m.group(1), m.group(2)))
    if not parsed:
        return ""
    parsed.sort()
    more = "…" if len(parsed) > 4 else ""
    parsed = parsed[:4]
    units = {u for _, _, u in parsed}
    if len(units) == 1:
        return "/".join(n for _, n, _ in parsed) + more + f" {units.pop()}"
    return "/".join(f"{n} {u}" for _, n, u in parsed) + more


def dose_note(strengths_a, strengths_b, high_alert: bool) -> str:
    """'Same drug, different strength (1 mg vs 5/10 mg).' plus a high-alert sentence if ``high_alert``."""
    a, b = fmt_strengths(strengths_a), fmt_strengths(strengths_b)
    out = "Same drug, different strength" + (f" ({a} vs {b})." if a and b and a != b else ".")
    if high_alert:
        out += " High-alert medicine: a strength mix-up can cause serious harm."
    return out


def extension_escalation(own: dict, sib: dict, own_display: str = "", sib_display: str = "") -> str:
    """Reason a brand extension is a full warning instead of a "Check the suffix" note ('' = note).

    ``own``/``sib`` are ``AlertIndex.unit_info`` dicts ('class', 'high_alert'). Escalated when
    the extension adds a high-alert drug (one product is high-alert and the other is not, or
    their high-alert categories differ), or when both therapeutic classes are known and differ.
    The ISMP category names are not shown to the user.
    """
    ha_o, ha_s = own.get("high_alert", ""), sib.get("high_alert", "")
    if ha_s and ha_s != ha_o:
        return (f"{sib_display or 'The other product'} contains a high-alert medicine, where a mix-up can cause "
                f"serious harm.")
    if ha_o and ha_o != ha_s:
        return f"{own_display or 'This product'} contains a high-alert medicine that the other product does not."
    co, cs = own.get("class", ""), sib.get("class", "")
    if co and cs and co != cs:
        return f"The two products are different types of medicine ({_nice(co)} vs {_nice(cs)})."
    return ""


def different_company(own: dict, sib: dict) -> bool:
    """True if both brand units have a known main manufacturer and they differ.

    Such a pair shares the stem but is not a brand extension in the CDSCO sense (one company
    adding a suffix), so it is labelled "Similar name, different company". Wording only: the
    note/escalation decision (``extension_escalation``) is the same.
    """
    mo, ms = own.get("manufacturer", ""), sib.get("manufacturer", "")
    return bool(mo and ms and mo != ms)


def use_phrase(use: str) -> str:
    """'Treatment of Hypertension (high blood pressure)' -> 'hypertension (high blood pressure)'."""
    u = re.sub(r"^(treatment|prevention|treatment and prevention) of\s+", "", str(use or "").strip(), flags=re.I)
    return u[:1].lower() + u[1:] if u[:2] and not u[:2].isupper() else u


def _nice(c: str) -> str:
    """'NEURO CNS' -> 'Neuro CNS' (short words are abbreviations)."""
    return " ".join(w if len(w) <= 3 else w.title() for w in str(c or "").split())


def verdict(likelihood_written: float, partner_display: str = "the other brand") -> str:
    """'written' / 'partner' / 'uncertain' reading of a context likelihood, as shown to the user."""
    if math.isnan(likelihood_written) or abs(likelihood_written - 0.5) < 1e-9:
        return "Uncertain: both are possible, confirm with your pharmacist."
    if likelihood_written > 0.5:
        return "The printed brand is the more likely one, given the other details on the prescription."
    return (f"The details on the prescription fit {partner_display} better than the printed brand; "
            f"please confirm with your doctor or pharmacist.")


def verdict_label(likelihood_written: float) -> str:
    """Short form of ``verdict`` for evaluation: 'written' | 'partner' | 'uncertain'."""
    if math.isnan(likelihood_written) or abs(likelihood_written - 0.5) < 1e-9:
        return "uncertain"
    return "written" if likelihood_written > 0.5 else "partner"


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

    def __init__(self, partners: pd.DataFrame, info: pd.DataFrame, same_name: set, known: dict | None = None,
                 cfg: dict | None = None, units: pd.DataFrame | None = None):
        self.partners = partners.groupby("stem", observed=True)
        self.partner_stems = set(partners["stem"])
        self.info = info.set_index("stem")
        self.same_name = same_name
        self.known = known or {}           # stem -> [(own variant, partner stem, partner variant, id)]
        self.cfg = cfg or load_config()
        # brand-unit level composition/class (Telma AM vs Telma H); optional, falls back to the stem
        self.units = units.set_index(["stem", "variant"]).sort_index() if units is not None else None
        self.unit_stems = set(units["stem"]) if units is not None else set()

    def unit_info(self, stem: str, variant: str = "") -> dict:
        """Like ``stem_info``, with display, composition, class and use of the brand unit (stem + variant).

        Without a unit table (older index files) a variant falls back to the stem's values.
        """
        d = self.stem_info(stem)
        if variant:
            d["display"] = f"{d['display']} {variant.upper()}"
        if self.units is not None and (stem, variant) in self.units.index:
            r = self.units.loc[(stem, variant)]
            d["composition"], d["class"] = r["composition"] or "", r["therapeutic_class"] or ""
            if "primary_use" in r.index and r["primary_use"]:
                d["use"] = r["primary_use"]
            ha = r["high_alert"] if "high_alert" in r.index else ""
            d["high_alert"] = ha if isinstance(ha, str) else ""     # '' or NaN: not high-alert
            mf = r["manufacturer"] if "manufacturer" in r.index else ""
            d["manufacturer"] = mf if isinstance(mf, str) else ""
        return d

    def stem_units(self, stem: str) -> pd.DataFrame:
        """All brand units of ``stem`` (variant, composition, class, ...), most products first."""
        if self.units is None or stem not in self.unit_stems:
            return pd.DataFrame(columns=["variant", "composition", "therapeutic_class", "n_products"])
        u = self.units.xs(stem, level="stem").reset_index()
        if "n_products" not in u:
            u["n_products"] = 0
        u["_len"] = u.variant.str.len()
        return u.sort_values(["n_products", "_len", "variant"], ascending=[False, True, True]).drop(columns="_len")

    def resolve_variant(self, stem: str, variant: str) -> tuple[str, str]:
        """(catalogue variant, status) for a printed or typed variant of ``stem``.

        status EXACT: the unit exists as written. RESOLVED: it matches a catalogue unit once
        release-type codes are ignored on both sides ('d' -> 'd pr', 'h sr' -> 'h'); if several
        match, the most common is used. NOT_FOUND: no unit matches; the written variant is
        returned and the caller must not show a composition for it.
        """
        variant = " ".join(str(variant or "").lower().split())
        if self.units is None or stem not in self.unit_stems:
            return variant, EXACT
        u = self.stem_units(stem)
        if variant in set(u.variant):
            return variant, EXACT

        def core(v: str) -> tuple:
            return tuple(t for t in v.split() if t not in RELEASE_SUFFIXES)
        hit = u[[core(v) == core(variant) for v in u.variant]]
        if len(hit):
            return str(hit.variant.iloc[0]), RESOLVED
        return variant, NOT_FOUND

    def unit_suffixes(self) -> dict[str, set[str]]:
        """stem -> first suffix word of each of its units, for ``BrandMatcher(unit_variants=...)``."""
        if self.units is None:
            return {}
        out: dict[str, set[str]] = {}
        for stem, v in self.units.index:
            if v:
                out.setdefault(stem, set()).add(v.split()[0])
        return out

    def stem_ingredients(self) -> dict[str, set[str]]:
        """stem -> ingredient names in its units' compositions, for ``BrandMatcher(ingredients=...)``
        (recognising compositions printed under a brand line)."""
        comps = pd.concat([self.info["composition"].rename_axis("stem").reset_index()] +
                          ([self.units.reset_index()[["stem", "composition"]]] if self.units is not None else []))
        out: dict[str, set[str]] = {}
        for stem, c in zip(comps["stem"].astype(str), comps["composition"]):
            if isinstance(c, str) and c:
                out.setdefault(stem, set()).update(x.strip() for x in c.split(" + ") if x.strip())
        return out

    def closest_units(self, stem: str, variant: str = "", n: int = 3) -> list[dict]:
        """Up to ``n`` units of ``stem`` closest in spelling to ``variant`` (then most common first),
        shown when a written variant is not found."""
        u = self.stem_units(stem)
        if u.empty:
            return []
        u = u.assign(_sim=[fuzz.ratio(variant, v) for v in u.variant])
        u = u.sort_values("_sim", ascending=False, kind="stable")
        return [self.unit_info(stem, v) for v in u.variant.head(n)]

    def extension_siblings(self, stem: str, variant: str, n: int | None = None) -> list[Partner]:
        """Other units of the same brand with *different* ingredients (brand-extension alerts).

        Units with the same composition (only strength, pack or release type differ) and units
        without a listed composition are left out; one unit per composition, the most common first.
        """
        n = self.cfg.get("max_extension_siblings", 3) if n is None else n
        own_info = self.unit_info(stem, variant)
        own = own_info["composition"]
        if not own:
            return []
        u = self.stem_units(stem)
        u = u[(u.variant != variant) & (u.composition != "") & (u.composition != own)].drop_duplicates("composition")
        tiers = {}
        if stem in self.partner_stems:
            g = self.partners.get_group(stem)
            g = g[(g["variant"] == variant) & (g["partner"] == stem)]
            tiers = dict(zip(g["partner_variant"].astype(str), g["tier"].astype(str)))
        out = []
        for v in u.variant.head(n):
            i = self.unit_info(stem, v)
            why = extension_escalation(own_info, i, own_info["display"], i["display"])
            out.append(Partner(stem=stem, variant=v, display=i["display"], composition=i["composition"],
                               therapeutic_class=i["class"], confusability=math.nan,
                               tier=tiers.get(v, "") if why else "", kind="brand extension", alert_type=EXTENSION,
                               use=i["use"], note=not why, escalation=why,
                               different_company=different_company(own_info, i)))
        return out

    def stem_info(self, stem: str) -> dict:
        r = self.info.loc[stem] if stem in self.info.index else None
        if r is None:
            return {"display": stem, "strengths": set(), "forms": set(), "class": "", "composition": "", "use": "",
                    "high_alert": "", "manufacturer": ""}
        return {"display": r["display"], "strengths": set(filter(None, str(r["strengths"]).split("|"))),
                "forms": set(filter(None, str(r["forms"]).split("|"))),
                "class": r["therapeutic_class"] or "", "composition": r["composition"] or "",
                "use": r["primary_use"] or "", "high_alert": "", "manufacturer": ""}

    def _model_partners(self, stem: str, variant: str) -> list[Partner]:
        """All index partners of (stem, variant), best risk first (index order)."""
        if stem not in self.partner_stems:
            return []
        out, seen = [], set()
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
        return out

    def alerts_for(self, stem: str, variant: str, strength: str, form: str, co_classes: list[str],
                   use_known: bool = True, policy: str = "tiered", extensions: bool = False) -> list[Partner]:
        """Partners to show for one medicine, known confusions first.

        ``policy="tiered"``: known confusions + filtered possible confusions (config);
        ``policy="all"``: every index partner (no tier/count filter), for comparison.
        ``use_known=False`` leaves out known confusions (model-only evaluation).
        ``extensions=True`` adds brand-extension siblings (``extension_siblings``) after the known
        confusions; model partners for the same units are then not repeated. Off by default so
        the Phase 5 evaluation policies stay as reported; the app turns it on.
        """
        all_model = self._model_partners(stem, variant)
        known = []
        if use_known:
            # entries: (own variant, partner stem, partner variant, id). Different-stem pairs apply to every
            # variant of the brand; a pair inside one stem (Telma-AM / Telma-H) shows the other unit(s).
            for _, ps, pv, pid in self.known.get(stem, []):
                if not ps or (ps, pv) == (stem, variant) or any((k.stem, k.variant) == (ps, pv) for k in known):
                    continue
                m = next((p for p in all_model if (p.stem, p.variant) == (ps, pv)), None)
                pi = self.unit_info(ps, pv)
                known.append(Partner(stem=ps, variant=pv, display=m.display if m else pi["display"],
                                     composition=m.composition if m else pi["composition"],
                                     therapeutic_class=m.therapeutic_class if m else pi["class"],
                                     confusability=m.confusability if m else math.nan, tier=m.tier if m else "",
                                     kind=f"published LASA pair ({pid})", alert_type=KNOWN))
        kunits = {(k.stem, k.variant) for k in known}
        ext = [e for e in self.extension_siblings(stem, variant) if (e.stem, e.variant) not in kunits] if extensions else []
        kunits |= {(e.stem, e.variant) for e in ext}
        model = [p for p in all_model if (p.stem, p.variant) not in kunits]
        if policy == "tiered":
            model = [p for p in model if p.confusability >= self.cfg["model_alert_min"] or p.kind == "brand extension"]
            model = [p for p in model if p.tier in self.cfg["possible_tiers"]][: self.cfg["max_possible_per_medicine"]]
        elif policy != "all":
            raise ValueError(f"unknown policy {policy!r}")
        out = known + ext + model
        w = self.stem_info(stem)
        own = self.unit_info(stem, variant)
        for p in out:
            pinfo = self.stem_info(p.stem)
            p.likelihood_written, p.reasons = context_likelihood(w, pinfo, strength, form, co_classes)
            pu = self.unit_info(p.stem, p.variant)
            if not p.use:
                p.use = pu["use"]
            if p.alert_type != EXTENSION and own["composition"] and p.composition == own["composition"]:
                p.dose_note = dose_note(w["strengths"], pinfo["strengths"],
                                        bool(own["high_alert"] or pu["high_alert"]))
        return out


def load_alert_index(processed_dir, cfg: dict | None = None) -> AlertIndex:
    """Load the tables written by scripts/phase5_build_alert_index.py."""
    d = Path(processed_dir)
    partners = pd.read_parquet(d / "rx_alert_partners.parquet")
    for c in partners.columns:             # repeated strings as categories: ~70 MB -> ~17 MB (app memory)
        if not pd.api.types.is_numeric_dtype(partners[c]):
            partners[c] = partners[c].astype("category")
    info = pd.read_parquet(d / "rx_stem_info.parquet")
    same = {tuple(x) for x in json.loads((d / "rx_same_name.json").read_text(encoding="utf-8"))}
    known = {k: [tuple(x) for x in v] for k, v in json.loads((d / "rx_known_pairs.json").read_text(encoding="utf-8")).items()}
    units = pd.read_parquet(d / "rx_unit_info.parquet") if (d / "rx_unit_info.parquet").exists() else None
    return AlertIndex(partners, info, same, known, cfg, units)
