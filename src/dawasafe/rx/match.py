"""OCR text -> medicine lines -> catalogue brands (Phase 5b).

1. A text segment is a *medicine candidate* if its first word is (close to) a
   dosage-form abbreviation (Tab., Cap., Syp., Inj., ...) or it contains a
   strength (a number with a unit). Header and column words are skipped.
2. The leading list number and form word are removed, and the line is cut at
   the first dosing/duration/price column (OCR engines often read a table row
   as one line: "Tab. Fmx CV 500mg/125mg 1-1-1 x 10 days"); the rest is parsed
   with the brand parser into stem, variant, strength.
3. The stem is looked up in the catalogue: exact match first, then the closest
   stem by rapidfuzz ratio (>= MATCH_MIN, same first letter). OCR errors such as
   'Olvanee' -> 'olvance' are fixed here; the match score is kept so that
   low-confidence matches can be shown as such. Before the fuzzy step, a stem
   written together with its suffix ("PanD") is split when the matcher knows the
   brand's suffixes (``unit_variants``) and the end of the word is one of them.

Version 2 rules (2026-10-24, after the error analysis of the 39 real printed prescriptions;
general patterns only, see ``clean_line`` and ``BrandMatcher.candidate``):
- a list number glued to the line ("6)VELTAM", "5NICARDIA", ")TAB") is removed;
- a form word joined to the name by a dot, comma or colon ("TAB.ISMET", "INJ.LANTUS") is split off;
- "T" / "C" before a name are read as tablet / capsule ("T Ecosprin 75mg");
- letters OCR confuses with digits are mapped back in strengths ("2OMG" -> "20MG", "BOMG" -> "80MG",
  "S0/500" -> "50/500"): only in a token that ends in a unit (with a real digit, or all capitals),
  or that starts with a digit or is a ratio with a digit, so names such as "B12" or "Lobg" are untouched;
- a line is also a medicine line when a form word follows the name ("KETOHALTS DS TAB") or when the
  name ends in a bare number or ratio of at most 4 digits ("PANTOCID 40", "TELMA AM 40 + 5"; not IDs);
- text in brackets after the name (usually the composition) is cut ("FOLVITE (FOLIC ACID 5 MG)");
- more header/column words are skipped (Composition, Timing, Notes, ...).
Version 1 (the pre-declared rules) is the main real-prescription result; version 2 on the same 39
prescriptions is reported only as "after error analysis (optimistic)".

Composition lines (app improvement, 2026-10-25; ``match_segments(compositions=True)``, used by the app,
off in the Phase 5/6 evaluation scripts so the reported results are unchanged): lines that list the
ingredients of the medicine above ("ALPHA LIPOIC ACID 200 MG + CHROMIUM ...", "CINNARIZINE (75 MG)",
possibly wrapped over several lines) are attached to that medicine instead of being matched as brands;
see ``BrandMatcher.composition_lines`` and dawasafe.rx.printed_composition.

Bill quantities (app rule, post-evaluation 2026-10-26, after the frozen fresh-set evaluation; on only with
``app_rules=True``): a leading bill quantity ("15xTAB", "10 x CAP", "1x30 CA", "2 STRIP", also with OCR digit
look-alikes "1OxCAP", "1.5xTAB") is removed, and a row that starts with one is an item line; a quantity read
as its own cell is joined to the product cell in the same row (``strip_quantity``, ``join_quantity_cells``).

Returns one MatchedMedicine per accepted line. Matching only identifies what is
printed; LASA alerts are added in dawasafe.rx.alerts.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

from dawasafe.data.brand_parser import parse_name
from dawasafe.rx.printed_composition import IngredientVocab, comparison_key, own_match, split_chunks

MATCH_MIN = 85
FORM_WORDS = {"tab": "tablet", "tabs": "tablet", "tablet": "tablet", "cap": "capsule", "caps": "capsule",
              "capsule": "capsule", "syp": "syrup", "syrup": "syrup", "inj": "injection", "injection": "injection",
              "susp": "suspension", "oint": "ointment", "drops": "drop", "drop": "drop", "cream": "cream",
              "gel": "gel", "lotion": "lotion", "soln": "solution", "eye": "eye drop", "ear": "ear drop",
              "nasal": "nasal spray", "spray": "nasal spray", "dry": "dry syrup", "tablets": "tablet",
              "capsules": "capsule", "powder": "powder", "pow": "powder", "sachet": "sachet"}
SHORT_FORMS = {"t": "tablet", "c": "capsule"}      # "T. Pan 40", "C. Pantop": first word only
SKIP = {"patient", "signature", "medicine", "dose", "duration", "item", "qty", "mrp", "amount", "total", "date",
        "reg", "rx", "opd", "prescription", "tax", "invoice", "composition", "timing", "notes", "note", "advice",
        "diagnosis", "remarks", "instructions", "instruction", "schedule", "route", "frequency", "dosage", "daily",
        "morning", "night", "investigations", "continue", "name", "sno", "sr", "no", "drug", "medicines",
        "medication", "days", "months", "weeks"}
_STRENGTH = re.compile(r"\d+(\.\d+)?\s*(mg|mcg|g|ml|iu|%|units?)\b", re.I)
# list markers other than numbers (app rules, 2026-10-25): "i)", "(ii)", "iv.", "a)" ... "h)"; "C." and "T." stay forms
_LIST_MARKER = re.compile(r"^\s*[(\[]?(?:(?:[ivx]{1,4}|[a-h])\s*[)\]]|[ivx]{1,4}\.(?=\s|[A-Za-z]{2}))\s*", re.I)
_LIST_START = re.compile(r"^\s*[(\[]?\d{1,2}\s*[.)\]]|" + _LIST_MARKER.pattern[1:], re.I)
SHORT_STEM = 2             # brand names of at most 2 letters match only when the line is just that brand
# bill quantity at the start of a row (app rules, post-evaluation 2026-10-26): "15xTAB", "10 x CAP", "1x30 CA",
# "2 STRIP", "10 NOS"; digits as OCR misreads them ("1OxCAP", "1.5xTAB", "1SxTAB"); the count must start
# with a real digit. A number after the "x" is a pack size, unless a unit follows ("2 x 500 mg" keeps 500 mg).
_QNUM = r"\d(?:[.,]?[0-9OoIlS]){0,2}"
_PACK = r"(?:strips?|stp|nos|pcs?|box(?:es)?|btls?|bottles?|pkts?|packs?|vials?|amps?|ampoules?|tubes?|ca)"
_QFORM = r"(?:tabs?|tablets?|caps?|capsules?|syp|inj|susp|oint|drops?|cream|gel|lotion|soln|sachet)"
# the "x" must be followed by a space, a digit, the end, or a pack/form word: "3 XYLOCAINE" is a list number
_QTY = re.compile(rf"^\s*(?:{_QNUM}\s*[x×*](?=\s|\d|$|(?:{_PACK}|{_QFORM})\b)\s*(?:\d(?:[.,]?[0-9OoIlS]){{0,3}}\b(?!\s*(?:mg|mcg|ml|gm?|iu|%))\s*)?"
                  rf"(?:{_PACK}\b\.?\s*)?|{_QNUM}\s+{_PACK}\b\.?\s*)", re.I)
COMPOSITION_GAP = 2        # a composition line may follow its medicine line after at most 2 other segments
COMPOSITION_REACH = 4      # with OCR boxes: at most 4 line heights below its medicine line
_LEAD_WORD = re.compile(r"^\W*([A-Za-z]{6,})")
LABEL_MIN = 85             # "Composition" label as OCR reads it: rapidfuzz ratio on the first letters of the line


def composition_label(text: str) -> int:
    """Length of a leading "Composition :" label, also as OCR reads it ("Compositon", "Camposition",
    "LComposition", "COMPOSiON:", "GOMPOSItION", "CompositionClopidogrel ..."), or of a lone leading ':'
    left by a split label; 0 if there is none."""
    m = _LEAD_WORD.match(text)
    if m:
        word, best, end = m.group(1).lower(), 0.0, 0
        for k in range(9, min(len(word), 13) + 1):
            r = fuzz.ratio(word[:k], "composition")
            if r > best:
                best, end = r, m.start(1) + k
        if best >= LABEL_MIN:
            return end + len(re.match(r"\s*[:\-.]?\s*", text[end:]).group())
    c = re.match(r"^\s*:\s*", text)
    return c.end() if c else 0


_DOSE_ONLY = re.compile(r"\d\s*(mg|mcg|ml|g|gm|iu|%|units?)\b|\d\s*\)", re.I)   # "50IU)", "(75 MG)"; not "1-0-0"
_LEAD_NUM = re.compile(r"^\s*\(?\d{1,2}[.)]?\s+")
_LEAD_GLUED = re.compile(r"^\s*(?:[(\[]?\d{1,2}\s*[.)\]]|[)\]]|\d{1,2}(?=[A-Z][A-Za-z]{2}))\s*")
_JOINED_FORM = re.compile(r"^([A-Za-z]{1,7})[.,:](?=[A-Za-z])")
_DIGITLIKE = str.maketrans("OoIlSB", "001158")
_UNIT_TOKEN = re.compile(r"^([0-9OoIlSB.]+)((?i:mg|mcg|ml|g|iu|gm))$")
_RATIO_TOKEN = re.compile(r"^[0-9OoIlSB.]+(?:[/+][0-9OoIlSB.]+)+$")
# a bare strength has at most 4 digits (IDs, phone and bill numbers are longer)
_BARE_NUMBER_END = re.compile(r"[A-Za-z]{3,}[A-Za-z\- ]*?[\s-]\d{1,4}(\.\d+)?(\s*[/+]\s*\d{1,4}(\.\d+)?)*\.?$")
# where the name part of a medicine line ends: dosing, duration, instructions, prices
_TAIL = re.compile(r"(\s\S{1,3}\s*-\s*\S{1,3}\s*-\s*\S{1,3}(\s|$)|\bSOS\b|\bx\s*\d+\s*(day|week|month)s?\b"
                   r"|\bcontinue\b|\(x\d\)|\b(after|before) food\b|\bat bedtime\b|\s\d+\.\d{2}\b)", re.I)


def _fix_digits(tok: str) -> str:
    """'2OMG' -> '20MG', 'BOMG' -> '80MG', 'S0/500' -> '50/500'; other tokens unchanged."""
    m = _UNIT_TOKEN.match(tok)
    if m and (any(c.isdigit() for c in m.group(1)) or (len(m.group(1)) >= 2 and tok.isupper())):
        return m.group(1).translate(_DIGITLIKE) + m.group(2)
    if _RATIO_TOKEN.match(tok) and any(c.isdigit() for c in tok):
        return tok.translate(_DIGITLIKE)
    if tok[:1].isdigit() and _UNIT_TOKEN.match(tok) is None and re.fullmatch(r"[0-9OoIlSB.]+", tok):
        return tok.translate(_DIGITLIKE)
    return tok


def clean_line(text: str) -> str:
    """General OCR clean-up of one line before the medicine-line rules (version 2, see module docstring)."""
    s = _LEAD_GLUED.sub("", text.strip())
    m = _JOINED_FORM.match(s)
    if m and (m.group(1).lower() in FORM_WORDS or m.group(1).lower() in SHORT_FORMS):
        s = m.group(1) + " " + s[m.end():]
    return " ".join(_fix_digits(t) for t in s.split())


def name_part(text: str) -> str:
    """The text before the first dosing/duration/price column."""
    m = _TAIL.search(text)
    return text[:m.start()].strip() if m else text.strip()


def strip_list_marker(text: str) -> str:
    """'i) TAB, PRAZINDIA 2,5MG' -> 'TAB, PRAZINDIA 2,5MG'; also '(ii)', 'iv.', 'a)'. Numbers are removed by
    ``clean_line``; 'C. ...' and 'T. ...' are kept (capsule / tablet)."""
    return _LIST_MARKER.sub("", text, count=1)


def strip_quantity(text: str) -> tuple[str, bool]:
    """('TAB NEBICARD H', True) for '15xTAB NEBICARD H'; also '1X30 CA BUDAMATE 200', '2 STRIP DOLO 650'.
    The text unchanged and False when it does not start with a bill quantity ('PAN 40', '500 MG', '1-0-1')."""
    m = _QTY.match(text)
    if not m or not m.group().strip():
        return text, False
    return text[m.end():], True


def is_quantity_cell(text: str) -> bool:
    """A bill cell holding only a quantity, with or without a pack or form word: '15xTAB', '3OXTAB', '2 STRIP'."""
    rest, q = strip_quantity(text)
    return q and re.sub(r"[^a-z]", "", rest.lower()) in {"", *FORM_WORDS}


def join_quantity_cells(segments: list[dict]) -> list[dict]:
    """Bills put the quantity in its own column, and OCR often reads it as its own segment: '15xTAB' then
    'NEBICARD H'. Each quantity-only cell is joined to the product cell in the same row: with OCR boxes, the
    nearest segment to its right whose vertical centre lies within the cell's height; without boxes (typed
    text), the next segment. The quantity cell becomes empty (its box is kept). Returns new dicts; the input
    is not changed."""
    out = [dict(s) for s in segments]
    boxes = [s.get("box") for s in segments]
    geo = bool(segments) and all(isinstance(b, (list, tuple)) and len(b) == 4 for b in boxes)
    for i, seg in enumerate(segments):
        if not is_quantity_cell(str(seg.get("text", ""))):
            continue
        if geo:
            x1, y1, x2, y2 = boxes[i]
            right = [j for j, b in enumerate(boxes) if j != i and b[0] >= x2 - 2 and y1 <= (b[1] + b[3]) / 2 <= y2
                     and str(segments[j].get("text", "")).strip() and not is_quantity_cell(str(segments[j]["text"]))]
            j = min(right, key=lambda k: boxes[k][0]) if right else None
        else:
            j = next((k for k in range(i + 1, len(segments)) if str(segments[k].get("text", "")).strip()), None)
            j = None if j is None or is_quantity_cell(str(segments[j]["text"])) else j
        if j is not None and out[i]["text"]:
            out[j]["text"] = f"{str(seg['text']).strip()} {out[j]['text']}"
            out[i]["text"] = ""
    return out


def printed_name(text: str) -> str:
    """The brand as printed, without list number, bill quantity, form words, strength or dosing:
    'TAB. SPETAM PLUS 1-0-1' -> 'Spetam PLUS'; 'Tolagen 4mg' -> 'Tolagen'; '15xTAB NEBICARD H' -> 'Nebicard H'."""
    toks = _LEAD_NUM.sub("", clean_line(strip_quantity(strip_list_marker(text))[0])).split()
    if len(toks) > 1 and (_form_word(toks[0]) or re.sub(r"[^a-z]", "", toks[0].lower()) in SHORT_FORMS):
        toks = toks[1:]
    s = re.sub(r"\s*\(.*$", "", name_part(" ".join(toks)))
    s = _STRENGTH.sub(" ", s)
    s = " ".join(w for w in s.split() if re.sub(r"[^a-z]", "", w.lower()) not in FORM_WORDS)
    s = re.sub(r"[\s\-]+\d+(\.\d+)?(\s*[/+]\s*\d+(\.\d+)?)*\.?$", "", s).strip(" .,-")
    if s.isupper():                    # 'SPETAM PLUS' -> 'Spetam PLUS' (short words are suffixes: DS, MR, D)
        s = " ".join(w.title() if i == 0 or len(w) > 4 else w for i, w in enumerate(s.split()))
    return s


@dataclass
class MatchedMedicine:
    """A medicine line read from the prescription and its catalogue match."""
    text: str                  # OCR text of the line
    query_stem: str            # stem parsed from the OCR text
    stem: str                  # matched catalogue stem ('' if none)
    variant: str
    strength: str
    form: str
    score: float               # 100 = exact stem match
    box: list | None = None
    composition_text: str = ""          # ingredients printed under the brand line (``compositions=True``)
    printed_ingredients: list = field(default_factory=list)   # recognised catalogue ingredient names in it
    printed_unknown: list = field(default_factory=list)       # parts of it not recognised as ingredients


def _form_word(tok: str) -> str:
    t = re.sub(r"[^a-z]", "", tok.lower())
    if not t:
        return ""
    if t in FORM_WORDS:
        return FORM_WORDS[t]
    best = process.extractOne(t, list(FORM_WORDS), scorer=fuzz.ratio, score_cutoff=75) if len(t) >= 3 else None
    return FORM_WORDS[best[0]] if best else ""


def short_brand_ok(text: str, stem: str, variant: str = "") -> bool:
    """A brand name of at most ``SHORT_STEM`` letters ('i', 'ab') is accepted only when the line is clearly
    just that brand: the letters of the printed name (without list marker, form word, strength and dosing)
    are the brand, with or without its suffix. Longer names are always accepted."""
    if len(stem) > SHORT_STEM:
        return True
    name = re.sub(r"[^a-z]", "", printed_name(text).lower())    # numbers are strengths: 'Tab. XL 80 4 mg/10 mg'
    return name in {re.sub(r"[^a-z]", "", stem), re.sub(r"[^a-z]", "", stem + variant.lower())}


class BrandMatcher:
    """Stem index over the catalogue (stems.parquet order)."""

    def __init__(self, stems: list[str], unit_variants: dict[str, set[str]] | None = None,
                 ingredients: dict[str, set[str]] | None = None, app_rules: bool = False):
        """``unit_variants``: stem -> first suffix words of its catalogue units ({'pan': {'d', 'l', ...}}),
        used to split "PanD" into Pan + D; without it, only exact and fuzzy stem matching are used.
        ``ingredients``: stem -> ingredient names of its units (``AlertIndex.stem_ingredients``), used to
        recognise composition lines; without it, ``compositions=True`` finds none.
        ``app_rules=True`` (the app; off in the Phase 5/6 evaluation scripts so their reported rules are
        unchanged): list markers such as "i)", "(ii)", "iv.", "a)" are removed before matching, and a brand
        name of at most ``SHORT_STEM`` letters matches only when the line is just that brand
        (``short_brand_ok``); bill quantities are removed and quantity cells joined to their product
        (``strip_quantity``, ``join_quantity_cells``; 2026-10-26)."""
        self.app_rules = app_rules
        self.stems = list(map(str, stems))
        self.unit_variants = unit_variants or {}
        self.ingredients = ingredients or {}
        self.vocab = IngredientVocab(set().union(*self.ingredients.values()) if self.ingredients else ())
        self.index = {s: i for i, s in enumerate(self.stems)}
        self.by_first = pd.Series(np.arange(len(self.stems))).groupby([s[:1] for s in self.stems]).apply(list).to_dict()

    def candidate(self, text: str) -> tuple[str, str] | None:
        """(remaining name text, form) if the segment looks like a medicine line, else None."""
        qty = False
        if self.app_rules:
            text, qty = strip_quantity(strip_list_marker(text))
        s = _LEAD_NUM.sub("", clean_line(text))
        toks = s.split()
        if not toks or re.sub(r"[^a-z]", "", toks[0].lower()) in SKIP:
            return None
        first = re.sub(r"[^a-z]", "", toks[0].lower())
        form = SHORT_FORMS.get(first, "") if len(toks) > 1 and toks[0].rstrip(".").isalpha() else ""
        form = form or _form_word(toks[0])
        if form:
            rest = " ".join(toks[1:])
            if form in ("eye drop", "ear drop", "nasal spray", "dry syrup") and len(toks) > 1:
                rest = " ".join(toks[2:]) if _form_word(toks[1]) else rest
            return (rest, form) if rest else None
        if _STRENGTH.search(s):
            return s, ""
        later = [FORM_WORDS[w] for w in (re.sub(r"[^a-z]", "", t.lower()) for t in toks[1:]) if w in FORM_WORDS]
        if later:                                     # form word after the name: "KETOHALTS DS TAB"
            return s, later[0]
        if _BARE_NUMBER_END.fullmatch(name_part(s)):  # bare number or ratio: "PANTOCID 40"
            return s, ""
        if qty and re.match(r"[A-Za-z]{3,}", s):       # bill row: the quantity marks an item ("1X30 CA BUDAMATE 200")
            return s, ""
        return None

    def split_suffix(self, stem: str) -> tuple[str, str] | None:
        """('pan', 'd') for 'pand' if 'pan' is a stem with a unit whose suffix starts with 'd'."""
        for k in range(len(stem) - 1, 1, -1):
            head, tail = stem[:k], stem[k:]
            if head in self.index and tail in self.unit_variants.get(head, ()):
                return head, tail
        return None

    def match_stem(self, stem: str) -> tuple[str, float]:
        if not stem:
            return "", 0.0
        if stem in self.index:
            return stem, 100.0
        pool = self.by_first.get(stem[:1], [])
        if not pool:
            return "", 0.0
        best = process.extractOne(stem, [self.stems[i] for i in pool], scorer=fuzz.ratio, score_cutoff=MATCH_MIN)
        return (best[0], float(best[1])) if best else ("", 0.0)

    def _starts_medicine(self, text: str) -> bool:
        """A list number or a dosage-form word at the start: a medicine line, never a composition line."""
        if _LIST_START.match(text) or (self.app_rules and strip_quantity(text)[1]):
            return True
        toks = clean_line(text).split()
        if not toks:
            return False
        first = re.sub(r"[^a-z]", "", toks[0].lower())
        return bool((first in SHORT_FORMS and len(toks) > 1 and toks[0].rstrip(".").isalpha())
                    or _form_word(toks[0]))

    def _is_composition(self, t: str, own_ings, prev_comp: bool, prev_text: str) -> bool:
        """Is text ``t`` a composition line, given the ingredients of the brand above it (``own_ings``) and
        whether the line above it is itself a composition line (``prev_comp``, its text ``prev_text``)?"""
        if self._starts_medicine(t):
            return False
        n = composition_label(t)
        if n and not t.lstrip().startswith(":"):
            return True                    # labelled "Composition": never a medicine line
        t = t[n:]
        chunks = split_chunks(t)
        known = [bool(self.vocab.lookup(c) or own_match(c, own_ings)) for c in chunks]
        wrapped = len(chunks) > 1 and "+" in t and known.count(False) == 1 and (not known[0] or not known[-1])
        if prev_comp:                      # continued only if the text shows it, or it names the brand's own ingredient
            own = {comparison_key(x) for x in own_ings}
            return (t[:1] in "+,&" or prev_text[-1:] in "+,&" or prev_text.count("(") > prev_text.count(")")
                    or (not chunks and bool(_DOSE_ONLY.search(t))) or wrapped
                    or any(comparison_key(self.vocab.lookup(c) or own_match(c, own_ings)) in own for c in chunks))
        if chunks and all(known):
            own = {comparison_key(x) for x in own_ings}
            one = self.vocab.lookup(chunks[0]) or own_match(chunks[0], own_ings)
            return len(chunks) > 1 or "+" in t or "(" in t or comparison_key(one) in own
        return wrapped

    def _line_above(self, i: int, boxes: list, done: set) -> list[int]:
        """Segments above segment ``i`` in the same column (horizontal overlap), nearest first, at most
        ``COMPOSITION_REACH`` line heights up; only segments already classified (``done``)."""
        x1, y1, x2, y2 = boxes[i]
        h = max(y2 - y1, 1)
        above = [j for j in done if min(x2, boxes[j][2]) - max(x1, boxes[j][0]) > 0
                 and (boxes[j][1] + boxes[j][3]) / 2 < (y1 + y2) / 2 and y1 - boxes[j][3] <= COMPOSITION_REACH * h]
        return sorted(above, key=lambda j: -boxes[j][3])

    def composition_lines(self, segments: list[dict], stems: dict[int, str] | None = None) -> dict[int, int]:
        """{index of a composition line: index of the medicine line above it}.

        ``stems``: segment index -> matched catalogue stem; computed here if not given.

        The medicine line "above": with OCR boxes on every segment, the nearest medicine line above it in
        the same column (horizontal overlap, at most ``COMPOSITION_REACH`` line heights up, skipping at most
        ``COMPOSITION_GAP`` other segments). OCR engines return a table row by row, mixed with the dose,
        route and duration cells, so the order of the segments is not used. Without boxes (typed text),
        the last medicine line at most ``COMPOSITION_GAP`` segments earlier.

        A segment that does not start with a list number or a form word is a composition line when
        (a part is known if it is a catalogue ingredient name, or an OCR misreading of an ingredient of
        the brand matched on the medicine line above, ``own_match``: "CONNARITINE(75 MG)" under Stugeron
        Forte; a leading ':' is ignored), and always when it starts with a "Composition" label, also as
        OCR misspells it (``composition_label``)
        - every part (split at '+', ',', '&') is known, and it has two or more parts, a '+' or brackets
          ("CINNARIZINE (75 MG)"), or its one ingredient is in the brand's catalogue compositions
          (otherwise a single unbracketed ingredient stays a generic-name medicine line); or
        - it has two or more parts and a '+', with one unknown part, first or last (a name cut by a
          line wrap: "... + CHROMIUM" / "PICOLINATE 200 MCG + ..."); or
        - it continues the composition line above, as the text shows: it starts with '+' or ',', the line
          above ends with one or has an unclosed bracket, it holds only a dose with a unit ("50IU)"), a
          name is cut by the wrap (as above), or it names an ingredient of the brand. A known ingredient
          alone is not enough: a generic-name medicine line below a composition stays a medicine.
        """
        if not self.ingredients:
            return {}
        if stems is None:
            stems = {i: m.stem for i, m in enumerate(map(self._match_one, segments)) if m is not None}
        texts = [str(seg.get("text", "")).strip() for seg in segments]
        boxes = [seg.get("box") for seg in segments]
        geo = bool(segments) and all(isinstance(b, (list, tuple)) and len(b) == 4 for b in boxes)
        out: dict[int, int] = {}
        medicine: set[int] = set()
        if geo:
            done: set[int] = set()
            for i in sorted(range(len(segments)), key=lambda k: (boxes[k][1], boxes[k][0])):
                if texts[i]:
                    for skipped, j in enumerate(self._line_above(i, boxes, done)):
                        if skipped > COMPOSITION_GAP:
                            break
                        if j in out or j in medicine:
                            owner = out.get(j, j)
                            own_ings = self.ingredients.get(stems.get(owner, ""), ())
                            if self._is_composition(texts[i], own_ings, j in out, texts[j]):
                                out[i] = owner
                            break
                    if i not in out and self.candidate(texts[i]) is not None:
                        medicine.add(i)
                done.add(i)
            return out
        owner, gap, prev_comp, prev_text = None, 0, False, ""
        for i, t in enumerate(texts):
            if not t:
                continue
            if owner is not None and gap <= COMPOSITION_GAP and self._is_composition(
                    t, self.ingredients.get(stems.get(owner, ""), ()), prev_comp, prev_text):
                out[i], gap, prev_comp, prev_text = owner, 0, True, t
                continue
            prev_comp = False
            if self.candidate(t) is not None:
                owner, gap = i, 0
            else:
                gap += 1
        return out

    def join_composition(self, lines: list[str]) -> str:
        """Join wrapped composition lines: with ' + ' where both sides are whole ingredients, else a space
        (a name cut by the wrap: 'CHROMIUM' + 'PICOLINATE 200 MCG' -> 'CHROMIUM PICOLINATE 200 MCG')."""
        out = ""
        for line in (x[composition_label(x):].strip() for x in lines):
            if not out or out[-1:] in "+,&" or line[:1] in "+,&":
                out = f"{out} {line}".strip()
                continue
            a, b = split_chunks(out), split_chunks(line)
            whole = not b or bool(a and self.vocab.lookup(a[-1]) and self.vocab.lookup(b[0]))
            out = f"{out} + {line}" if whole else f"{out} {line}"
        return out

    def _match_one(self, seg: dict) -> MatchedMedicine | None:
        c = self.candidate(seg["text"])
        if c is None:
            return None
        rest, form = c
        rest = re.sub(r"\s*\(.*$", "", rest) if re.match(r"\s*[A-Za-z]", rest) else rest   # bracketed composition
        p = parse_name(name_part(rest))
        if p["stem"] not in self.index and not p["variant"] and (sp := self.split_suffix(p["stem"])):
            p["stem"], p["variant"] = sp
        stem, score = self.match_stem(p["stem"])
        if not stem or (self.app_rules and not short_brand_ok(seg["text"], stem, p["variant"])):
            return None
        return MatchedMedicine(text=seg["text"], query_stem=p["stem"], stem=stem, variant=p["variant"],
                               strength=p["strength"], form=form or p["form"], score=score, box=seg.get("box"))

    def match_segments(self, segments: list[dict], compositions: bool = False) -> list[MatchedMedicine]:
        """``segments``: [{'text': ..., 'box': ...}] from an OCR engine.

        ``compositions=True`` (the app): composition lines are not matched as brands; their text is
        attached to the medicine line above (``composition_text``, ``printed_ingredients``). Off by
        default, so the Phase 5/6 evaluation scripts run the rules they report.
        With ``app_rules``, a bill cell holding only a quantity ("15xTAB") is joined to the product cell in the
        same row (``join_quantity_cells``).
        """
        if self.app_rules:
            segments = join_quantity_cells(segments)
        matched = {i: m for i, m in enumerate(map(self._match_one, segments)) if m is not None}
        if not compositions:
            return list(matched.values())
        comp = self.composition_lines(segments, {i: m.stem for i, m in matched.items()})
        lines: dict[int, list[str]] = {}
        for i, owner in comp.items():
            lines.setdefault(owner, []).append(segments[i]["text"])
        for owner, ls in lines.items():
            if owner in matched:
                m = matched[owner]
                m.composition_text = self.join_composition(ls)
                m.printed_ingredients, m.printed_unknown = self.vocab.read(m.composition_text,
                                                                           self.ingredients.get(m.stem, ()))
        return [m for i, m in matched.items() if i not in comp]
