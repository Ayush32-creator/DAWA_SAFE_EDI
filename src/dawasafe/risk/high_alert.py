"""Flag products whose drug is on the ISMP high-alert list (acute care).

Licensing: the ISMP list itself is not stored in the code. Drug names and
class examples are read at runtime from data/ground_truth/ismp_high_alert.csv
(git-ignored, produced in Phase 1). The code only holds:
- CLASS_PATTERNS: which pharmacological class names in the 250k table
  (action/chemical class) correspond to an ISMP class item, and
- the route rule: an item whose ISMP text restricts it to IV/IM/SC use only
  flags injectable products (form contains injection/infusion/...).

A product is high-alert if
1. one of its ingredients matches an ISMP specific drug, a class example or a
   CLASS_INGREDIENTS entry (all words of the name occur in the ingredient name), or
2. its action/chemical class matches a CLASS_PATTERNS entry, or
3. it is in therapeutic class ANTI NEOPLASTICS (ISMP "chemotherapeutic agents").
Route restrictions apply to all three.

Not mapped (cannot be read reliably from brand names; a stated limitation):
age-specific oral sedation in children, epidural/intrathecal route, dextrose
and sodium chloride concentration thresholds, sterile water volumes,
dialysis, cardioplegic and parenteral nutrition solutions.
"""
from __future__ import annotations

import re

import pandas as pd

from dawasafe.data.normalize import normalize_ingredient
from dawasafe.utils import paths

# ISMP class item (as parsed in Phase 1) -> regex on the 250k action/chemical class names.
CLASS_PATTERNS = {
    "opioids": r"^opioids|^opioid agonist$|μ-opioid|opioids- partial",
    "insulin": r"human insulin|insulin analogue",
    "sulfonylurea hypoglycemics": r"sulfonylurea",
    "anticoagulants": r"heparin(?! antagonist)|hydroxycoumarin",
    "direct oral anticoagulants and factor xa inhibitors": r"factor xa",
    "direct thrombin inhibitors": r"thrombin inhibitor",
    "glycoprotein iib/iiia inhibitors": r"glycoprotein iib",
    "thrombolytics": r"thrombolytic",
    "chemotherapeutic agents": r"alkylating|antimetabolite|cytotoxic|taxane|platinum|anthracycline|"
                               r"vinca|antimicrotubule",
    "antiarrhythmics": r"anti ?arrhythmic",
    "inotropic medications": r"inotrope|cardiac glycoside|phosphodiesterase-iii inhibitors \(hf\)",
    "adrenergic agonists": r"^sympathomimetics agonist$",
    "adrenergic antagonists": r"beta blocker(?! \(topical\))|alpha & beta blocker",
    "neuromuscular blocking agents": r"neuromuscular block",
    "anesthetic agents": r"general anaesthetic",
    "moderate sedation agents": r"^benzodiazepines$|alpha 2-adrenoceptor agonists \(anaesthetic\)",
}
# ISMP class item -> ingredient names that belong to it. Needed because the class
# pattern above only sees the 250k action class, and combination products
# (paracetamol + tramadol, chlorpheniramine + codeine) have none in the 250k join
# (data_issues row 49, fixed 2026-10-22). The list is every A-Z ingredient whose
# single-ingredient products carry an "opioids" action class under CLASS_PATTERNS;
# it is not an extra clinical judgement. Not included because no product has an
# opioid action class in the 250k table: dextromethorphan, pholcodine, noscapine
# (antitussives), loperamide, diphenoxylate (antidiarrhoeals), naloxone, naltrexone
# (antagonists).
CLASS_INGREDIENTS = {
    "opioids": ["buprenorphine", "butorphanol", "codeine", "dextropropoxyphene", "ethylmorphine",
                "fentanyl", "morphine", "nalbuphine", "pentazocine", "pethidine", "tapentadol",
                "tramadol"],
}
INJECTABLE_FORM = re.compile(r"injection|infusion|vial|syringe|pfs|cartridge|penfill|\bpen\b")
_ROUTE_INJECTION = re.compile(r"\b(iv|im|subcutaneous|intraosseous|injection)\b")
# A name match through an ISMP class example is skipped when the product's own
# action class shows another use (lidocaine injection is mostly a local anaesthetic).
EXAMPLE_EXCLUSIONS = {"antiarrhythmics": r"local an(a)?esthetic"}
_DRUG_NOISE = re.compile(r"\b(for injection|injection|concentrate|u-500)\b")


def _route(raw: str, qualifier: str) -> str:
    """'injection' if the ISMP text limits the item to injectable use, else 'any'."""
    q = f"{qualifier} {raw}".lower()
    if "oral" in str(qualifier).lower() or "all routes" in q:
        return "any"
    return "injection" if _ROUTE_INJECTION.search(q) else "any"


def load_rules(csv_path=None) -> pd.DataFrame:
    """Matching rules from ismp_high_alert.csv: one row per name or class pattern.

    Columns: kind ('name' | 'class'), key (ingredient words or class regex),
    item (ISMP item), route ('injection' | 'any').
    """
    ha = pd.read_csv(csv_path or paths.GROUND_TRUTH / "ismp_high_alert.csv").fillna("")
    rows = []
    for r in ha.itertuples(index=False):
        if "for children" in r.qualifier.lower():
            continue                      # age-specific item: not decidable from a brand name
        route = _route(r.raw, r.qualifier)
        if r.type == "drug":
            name = re.sub(r"\s+", " ", _DRUG_NOISE.sub(" ", r.item)).strip()
            item = "insulin" if name == "insulin" else r.item
            rows.append({"kind": "name", "key": normalize_ingredient(name), "item": item, "route": route})
        for ex in [e.strip() for e in r.examples.split(";") if e.strip()]:
            rows.append({"kind": "name", "key": normalize_ingredient(ex), "item": r.item, "route": route})
        if r.type == "class" and r.item in CLASS_PATTERNS:
            rows.append({"kind": "class", "key": CLASS_PATTERNS[r.item], "item": r.item, "route": route})
        if r.type == "class":
            for ing in CLASS_INGREDIENTS.get(r.item, []):
                rows.append({"kind": "name", "key": ing, "item": r.item, "route": route})
    return pd.DataFrame(rows).drop_duplicates(["kind", "key", "route"]).reset_index(drop=True)


class HighAlertMatcher:
    """Decide whether a product (ingredients, classes, form) is high-alert."""

    def __init__(self, rules: pd.DataFrame | None = None):
        self.rules = load_rules() if rules is None else rules
        self.names = [(set(k.split()), item, route) for k, item, route in
                      self.rules.loc[self.rules["kind"] == "name", ["key", "item", "route"]].itertuples(index=False)]
        self.classes = [(re.compile(k, re.I), item, route) for k, item, route in
                        self.rules.loc[self.rules["kind"] == "class", ["key", "item", "route"]].itertuples(index=False)]

    def match(self, ingredients: str, action_class: str = "", chemical_class: str = "",
              therapeutic_class: str = "", form: str = "") -> str:
        """Return the matching ISMP item ('' if none). ``ingredients`` is ' + '-joined."""
        injectable = bool(INJECTABLE_FORM.search(str(form).lower()))
        ok = lambda route: route == "any" or injectable  # noqa: E731
        act = "" if action_class is None or str(action_class) == "nan" else str(action_class).lower()
        for ing in [i for i in str(ingredients).split(" + ") if i]:
            words = set(ing.split())
            for key, item, route in self.names:
                if key <= words and ok(route):
                    excl = EXAMPLE_EXCLUSIONS.get(item)
                    if excl and act and re.search(excl, act):
                        continue
                    return item
        for cls in (action_class, chemical_class):
            cls = "" if cls is None or str(cls) == "nan" else str(cls).strip().lower()
            if cls:
                for pat, item, route in self.classes:
                    if pat.search(cls) and ok(route):
                        return item
        if str(therapeutic_class).strip().upper() == "ANTI NEOPLASTICS":
            return "chemotherapeutic agents"
        return ""
