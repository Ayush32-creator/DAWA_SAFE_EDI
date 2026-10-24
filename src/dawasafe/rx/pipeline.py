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

The strip check (prescription vs received strip) is not part of this module yet.
All output is decision support; see ``DISCLAIMER``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from dawasafe.data.brand_parser import parse_name
from dawasafe.rx.alerts import DISCLAIMER, EXACT, NOT_FOUND, AlertIndex, Partner
from dawasafe.rx.match import BrandMatcher, MatchedMedicine, name_part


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

    @property
    def not_found_note(self) -> str:
        if self.variant_status != NOT_FOUND:
            return ""
        near = "; ".join(f"{c['display']} ({c['composition'] or 'composition not listed'})" for c in self.closest)
        return f"{self.written} was not found in our data, which is from 2022" + (f"; closest: {near}." if near else ".")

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
                       use_known: bool = True, policy: str = "tiered", extensions: bool = False) -> PrescriptionReport:
    """Run matching and alerts on OCR ``segments`` ([{'text': ..., 'box': ...}]).

    ``use_known=False`` keeps only model-based partners (Phase 4 scores and brand
    extensions), without the known-confusion pairs; ``policy="all"`` shows every index partner
    (the policy before the known/possible split). The evaluation reports these settings.
    ``extensions=True`` adds brand-extension alerts (the app; not part of the Phase 5 policies).
    """
    return _report(matcher.match_segments(segments), index, use_known, policy, extensions)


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
                                  closest=index.closest_units(m.stem, m.variant) if status[i] == NOT_FOUND else []))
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
