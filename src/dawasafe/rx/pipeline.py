"""Prescription checker: OCR segments (or typed lines) -> medicines -> LASA alerts (Phase 5c).

Steps for one prescription:
1. ``BrandMatcher.match_segments`` finds the medicine lines and their catalogue brands.
2. For each matched medicine, ``AlertIndex.alerts_for`` lists "known confusion" partners
   (published pairs) and "possible confusion" partners (model; Critical tier, at most 2,
   see config/rx_alerts.json), each with danger tier and a context likelihood. The
   co-prescribed classes are the therapeutic classes of the *other* matched medicines.
3. A same-name warning is added when the brand name is used for unrelated drugs.

The strip check (prescription vs received strip) is not part of this module yet.
All output is decision support; see ``DISCLAIMER``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from dawasafe.rx.alerts import DISCLAIMER, AlertIndex, Partner
from dawasafe.rx.match import BrandMatcher, MatchedMedicine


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

    @property
    def flagged(self) -> bool:
        return bool(self.partners) or self.same_name_warning


@dataclass
class PrescriptionReport:
    medicines: list[MedicineReport]
    disclaimer: str = DISCLAIMER

    @property
    def flagged(self) -> list[MedicineReport]:
        return [m for m in self.medicines if m.flagged]


def check_prescription(segments: list[dict], matcher: BrandMatcher, index: AlertIndex,
                       use_known: bool = True, policy: str = "tiered") -> PrescriptionReport:
    """Run matching and alerts on OCR ``segments`` ([{'text': ..., 'box': ...}]).

    ``use_known=False`` keeps only model-based partners (Phase 4 scores and brand
    extensions), without the known-confusion pairs; ``policy="all"`` shows every index partner
    (the policy before the known/possible split). The evaluation reports these settings.
    """
    return _report(matcher.match_segments(segments), index, use_known, policy)


def _report(found: list[MatchedMedicine], index: AlertIndex, use_known: bool, policy: str = "tiered") -> PrescriptionReport:
    infos = [index.unit_info(m.stem, m.variant) for m in found]
    out = []
    for i, (m, info) in enumerate(zip(found, infos)):
        co = [inf["class"] for j, inf in enumerate(infos) if j != i]
        partners = index.alerts_for(m.stem, m.variant, m.strength, m.form, co, use_known=use_known, policy=policy)
        out.append(MedicineReport(medicine=m, display=info["display"], composition=info["composition"],
                                  therapeutic_class=info["class"], use=info["use"], partners=partners,
                                  same_name_warning=(m.stem, m.variant) in index.same_name))
    return PrescriptionReport(out)


def check_typed(lines: list[str], matcher: BrandMatcher, index: AlertIndex, use_known: bool = True) -> PrescriptionReport:
    """Same as ``check_prescription`` for brand names typed by the user, one per line.

    A typed line without a form word or strength ('Olvance') is still treated as a medicine
    (a placeholder form word is added for the matcher and removed again, so it is not used
    as a context clue).
    """
    found = []
    for t in filter(str.strip, lines):
        if matcher.candidate(t):
            found += matcher.match_segments([{"text": t}])
        else:
            for m in matcher.match_segments([{"text": f"Tab. {t}"}]):
                m.text, m.form = t, ""
                found.append(m)
    return _report(found, index, use_known)
