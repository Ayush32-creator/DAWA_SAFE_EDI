"""Prescription checker: OCR segments (or typed lines) -> medicines -> LASA alerts (Phase 5c).

Steps for one prescription:
1. ``BrandMatcher.match_segments`` finds the medicine lines and their catalogue brands.
   The printed suffix is resolved to a catalogue brand unit (``AlertIndex.resolve_variant``:
   "Pan D" -> "Pan-D Capsule PR"). If the unit does not exist, the medicine is reported as
   *not found exactly* with the closest units, and no composition is shown for it.
2. For each matched medicine, ``AlertIndex.alerts_for`` lists "known confusion" partners
   (published pairs) and "possible confusion" partners (model; Critical tier, at most 2,
   see config/rx_alerts.json), each with danger tier and a context likelihood. The
   co-prescribed classes are the therapeutic classes of the *other* matched medicines.
   With ``extensions=True`` (the app) brand-extension siblings with different ingredients
   are added as a third alert type: a soft "Check the suffix" note, not counted as a warning,
   unless escalated (high-alert drug added or a different therapeutic class).
3. A same-name warning is added when the brand name is used for unrelated drugs.
4. App improvements (2026-10-25, not used by the Phase 5/6 evaluations): a medicine that is not a
   catalogue product (``MedicineReport.found`` is False) gets one look-alike message naming the
   similar catalogue product(s) (``lookalike_message``) instead of their details; with
   ``compositions=True`` a composition printed under the brand is compared with the catalogue's
   (``composition_note``).

The strip check (prescription vs received strip) is not part of this module yet.
All output is decision support; see ``DISCLAIMER``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from dawasafe.data.brand_parser import parse_name
from dawasafe.rx.alerts import DISCLAIMER, EXACT, NOT_FOUND, AlertIndex, Partner, use_phrase
from dawasafe.rx.match import BrandMatcher, MatchedMedicine, name_part, printed_name
from dawasafe.rx.printed_composition import differs


@dataclass
class MedicineReport:
    """One medicine found on the prescription, what it is, and its possible mix-ups."""
    medicine: MatchedMedicine
    display: str               # brand unit as shown to the user (stem display + variant)
    composition: str
    therapeutic_class: str
    use: str
    partners: list[Partner] = field(default_factory=list)
    same_name_warning: bool = False
    variant_status: str = EXACT  # EXACT | RESOLVED | NOT_FOUND (see AlertIndex.resolve_variant)
    written: str = ""          # brand + suffix as printed/typed ('Pan D')
    closest: list[dict] = field(default_factory=list)   # closest catalogue units when NOT_FOUND
    printed: str = ""          # the brand exactly as printed ('Tolagen'), see match.printed_name
    lookalikes: list[dict] = field(default_factory=list)  # catalogue products with a similar name (not found)

    @property
    def found(self) -> bool:
        """The printed brand is a catalogue product: exact stem and a known suffix. Otherwise the matched
        brand is only a similar name, and its composition, class, use and alerts are not this medicine's."""
        return self.medicine.score >= 100 and self.variant_status != NOT_FOUND

    @property
    def not_found_note(self) -> str:
        """Kept for the variant-only case (exact stem, unknown suffix); see ``lookalike_message``."""
        if self.variant_status != NOT_FOUND:
            return ""
        near = "; ".join(f"{c['display']} ({c['composition'] or 'composition not listed'})" for c in self.closest)
        return f"{self.written} was not found in our data, which is from 2022" + (f"; closest: {near}." if near else ".")

    @property
    def lookalike_message(self) -> str:
        """One message for a medicine not found in the catalogue: the similar catalogue name(s) as a
        look-alike warning, never as this medicine's details (app improvement, 2026-10-25)."""
        if self.found or not self.lookalikes:
            return ""

        def describe(u: dict) -> str:
            about = [u["composition"]] if u["composition"] else []
            if u["use"]:
                about.append(f"used for {use_phrase(u['use'])}")
            return f"{u['display']} ({', '.join(about)})" if about else u["display"]
        names = [describe(u) for u in self.lookalikes]
        head = (f"A medicine with a similar name, {names[0]}, exists." if len(names) == 1 else
                f"Medicines with a similar name exist: {'; '.join(names)}.")
        return (f"{head} Check that your strip says {self.printed or self.written}; if unsure, confirm with your "
                f"pharmacist.")

    @property
    def composition_note(self) -> str:
        """Neutral note when the composition printed under the brand differs from the catalogue's."""
        m = self.medicine
        if not self.found or not differs(m.printed_ingredients, m.printed_unknown, self.composition):
            return ""
        return (f"The composition printed on your prescription differs from our data (2022), which lists "
                f"{self.composition}. The product may have changed; confirm with your pharmacist.")

    @property
    def warnings(self) -> list[Partner]:
        """Partners shown as warnings (soft brand-extension notes left out)."""
        return [p for p in self.partners if p.is_warning]

    @property
    def notes(self) -> list[Partner]:
        """Brand-extension "Check the suffix" notes: informational, no tier, not counted as warnings."""
        return [p for p in self.partners if not p.is_warning]

    @property
    def flagged(self) -> bool:
        """Has a warning: a partner warning or a same-name warning. Notes alone do not count."""
        return bool(self.warnings) or self.same_name_warning


@dataclass
class PrescriptionReport:
    medicines: list[MedicineReport]
    disclaimer: str = DISCLAIMER

    @property
    def flagged(self) -> list[MedicineReport]:
        return [m for m in self.medicines if m.flagged]


def check_prescription(segments: list[dict], matcher: BrandMatcher, index: AlertIndex,
                       use_known: bool = True, policy: str = "tiered", extensions: bool = False,
                       compositions: bool = False) -> PrescriptionReport:
    """Run matching and alerts on OCR ``segments`` ([{'text': ..., 'box': ...}]).

    ``use_known=False`` keeps only model-based partners (Phase 4 scores and brand
    extensions), without the known-confusion pairs; ``policy="all"`` shows every index partner
    (the policy before the known/possible split). The evaluation reports these settings.
    ``extensions=True`` adds brand-extension alerts (the app; not part of the Phase 5 policies).
    ``compositions=True`` attaches printed composition lines to the medicine above instead of matching
    them as brands (the app; ``BrandMatcher.match_segments``).
    """
    return _report(matcher.match_segments(segments, compositions=compositions), index, use_known, policy, extensions)


def _report(found: list[MatchedMedicine], index: AlertIndex, use_known: bool, policy: str = "tiered",
            extensions: bool = False) -> PrescriptionReport:
    written = [index.unit_info(m.stem, m.variant)["display"] for m in found]
    status = []
    for m in found:                       # printed suffix -> catalogue unit ("d" -> "d pr")
        m.variant, st = index.resolve_variant(m.stem, m.variant)
        status.append(st)
    infos = [index.unit_info(m.stem, m.variant) for m in found]
    for info, st in zip(infos, status):
        if st == NOT_FOUND:               # never show the stem's composition for an unknown variant
            info["composition"] = info["class"] = info["use"] = ""
    out = []
    for i, (m, info) in enumerate(zip(found, infos)):
        co = [inf["class"] for j, inf in enumerate(infos) if j != i]
        partners = index.alerts_for(m.stem, m.variant, m.strength, m.form, co, use_known=use_known, policy=policy,
                                    extensions=extensions and status[i] != NOT_FOUND)
        out.append(MedicineReport(medicine=m, display=info["display"], composition=info["composition"],
                                  therapeutic_class=info["class"], use=info["use"], partners=partners,
                                  same_name_warning=(m.stem, m.variant) in index.same_name,
                                  variant_status=status[i], written=written[i],
                                  closest=index.closest_units(m.stem, m.variant) if status[i] == NOT_FOUND else [],
                                  printed=printed_name(m.text)))
        r = out[-1]
        if not r.found:                   # similar catalogue names, shown only as a look-alike warning
            r.lookalikes = (r.closest if m.score >= 100 else r.closest[:1]) if status[i] == NOT_FOUND else [dict(info)]
    return PrescriptionReport(out)


def check_typed(lines: list[str], matcher: BrandMatcher, index: AlertIndex, use_known: bool = True,
                extensions: bool = False) -> PrescriptionReport:
    """Same as ``check_prescription`` for brand names typed by the user, one per line.

    A typed line without a form word or strength ('Olvance', 'Pan D capsule') is still treated
    as a medicine: a placeholder form word is added for the matcher and removed again, so only
    a form the user typed ('capsule') is used as a context clue.
    """
    found = []
    for t in filter(str.strip, lines):
        if matcher.candidate(t):
            found += matcher.match_segments([{"text": t}])
        else:
            for m in matcher.match_segments([{"text": f"Tab. {t}"}]):
                m.text, m.form = t, parse_name(name_part(t))["form"]
                found.append(m)
    return _report(found, index, use_known, extensions=extensions)
