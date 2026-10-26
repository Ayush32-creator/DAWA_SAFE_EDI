"""Phase 6 prep: real printed prescriptions (team-collected, already cropped to the medicine section).

Steps (run in order; each prints only counts, never image content):

  strip    remove metadata from every image in data/prescriptions/real/printed/,
           data/prescriptions/real/handwritten/ and data/prescriptions/real/excluded/ (when present),
           losslessly. Re-run it after any
           manual edit (e.g. redaction), because image editors can write metadata back.
           JPEG: APP1-APP15 segments (EXIF, XMP, IPTC, maker notes: location, date, device) and
           comment segments are dropped without re-encoding; only APP0 JFIF, APP2 ICC colour profile
           and APP14 Adobe (needed to decode colours) are kept. Other formats are re-saved from
           pixels only. Every image is checked afterwards for remaining EXIF/XMP/IPTC/comments.
           With --set real_v2: data/prescriptions/real_v2/printed/ instead (the fresh test set).
  hash     perceptual hashes (64-bit difference hash and average hash, Pillow + NumPy) for every
           pair of images; pairs with a small Hamming distance are written as duplicate
           *candidates* to data/prescriptions/real/duplicate_candidates.csv. Candidates must be
           checked by eye before anything is moved.
           With --set real_v2: every fresh image (real_v2/printed/new_NNN) is compared with every
           other fresh image and with every earlier image (real/printed/ rx_001-rx_039,
           real/dev/, real/excluded/, real/duplicates/); pairs of two earlier images are not
           listed. Output: data/prescriptions/real_v2/duplicate_candidates.csv.
  apply    --duplicates a.jpeg,b.jpeg  move the confirmed duplicates to
           data/prescriptions/real/duplicates/ (not deleted), then rename the remaining images in
           their current sort order to rx_001.jpg, rx_002.jpg, ... (.jpeg -> .jpg; other
           extensions kept) and write data/prescriptions/real/file_mapping.csv
           (original_name, new_name, status).
           --exclude c.jpeg  images that do not belong in the printed set (not a prescription, or a
           handwritten prescription) are moved to data/prescriptions/real/excluded/ (not deleted)
           and get no rx number.
  number-handwritten
           handwritten prescriptions (team decision 2026-10-24: 10-15 images in
           data/prescriptions/real/handwritten/, reported separately from the printed ones). Every image
           there that is not yet numbered gets the next number after the highest rx number in use
           (printed rx_001-rx_039, so the first is rx_040), in file-name order, as rx_NNN.jpg; the rows
           are appended to file_mapping.csv with status "handwritten". Run strip and hash first.

data/ is git-ignored: images, the mapping and the labels never enter Git.

Run:  python scripts/real_rx_prepare.py strip
      python scripts/real_rx_prepare.py hash
      python scripts/real_rx_prepare.py apply --duplicates rx_040.jpeg --exclude rx_041.jpeg,rx_042.jpeg
      python scripts/real_rx_prepare.py number-handwritten
      python scripts/real_rx_prepare.py --set real_v2 strip
      python scripts/real_rx_prepare.py --set real_v2 hash
"""
from __future__ import annotations

import argparse
import csv
import itertools
import re
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from dawasafe.utils import paths

REAL = paths.ROOT / "data" / "prescriptions" / "real"
PRINTED = REAL / "printed"
HANDWRITTEN = REAL / "handwritten"
DUPES = REAL / "duplicates"
EXCLUDED = REAL / "excluded"
DEV = REAL / "dev"                       # development example(s): never in any evaluation
REAL_V2 = paths.ROOT / "data" / "prescriptions" / "real_v2"   # fresh test set (team, 2026-10-26)
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
KEEP_APP = {0xE0: b"JFIF\x00", 0xE2: b"ICC_PROFILE\x00", 0xEE: b"Adobe"}   # marker -> required prefix
NEAR = 10            # Hamming distance (of 64 bits) at or below which a pair is a candidate


def images(folder: Path = PRINTED) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTS)


def strip_jpeg(data: bytes) -> bytes:
    """JPEG bytes without metadata segments (lossless: entropy-coded data is copied unchanged)."""
    if data[:2] != b"\xff\xd8":
        raise ValueError("not a JPEG")
    out, i = bytearray(b"\xff\xd8"), 2
    while i < len(data):
        if data[i] != 0xFF:                       # entropy-coded data after a scan: copy to next marker
            j = i
            while j < len(data) - 1 and not (data[j] == 0xFF and data[j + 1] not in (0x00, *range(0xD0, 0xD8))):
                j += 1
            out += data[i:j]
            i = j
            if j >= len(data) - 1:
                out += data[j:]
                break
            continue
        m = data[i + 1]
        if m == 0xFF:                             # fill byte
            i += 1
            continue
        if m == 0xD9:                             # end of image
            out += b"\xff\xd9"
            break
        if m in (0x01, *range(0xD0, 0xD8)):       # markers without a length
            out += data[i:i + 2]
            i += 2
            continue
        ln = int.from_bytes(data[i + 2:i + 4], "big")
        seg = data[i:i + 2 + ln]
        body = seg[4:]
        drop = m == 0xFE or (0xE0 <= m <= 0xEF and not (m in KEEP_APP and body.startswith(KEEP_APP[m])))
        if not drop:
            out += seg
        i += 2 + ln
        if m == 0xDA:                             # start of scan: entropy data follows
            continue
    return bytes(out)


def has_metadata(p: Path) -> bool:
    """True if the image still carries EXIF, XMP, IPTC, a comment or a non-JFIF APP segment."""
    im = Image.open(p)
    if len(im.getexif()) or any(k in im.info for k in ("exif", "xmp", "XML:com.adobe.xmp", "comment", "photoshop")):
        return True
    if im.format == "JPEG":
        return strip_jpeg(p.read_bytes()) != p.read_bytes()
    return False


def cmd_strip(folders: tuple[Path, ...] = (PRINTED, HANDWRITTEN, EXCLUDED)) -> None:
    files = [p for f in folders if f.is_dir() for p in images(f)]
    for p in files:
        im = Image.open(p)
        if im.format == "JPEG":
            data = p.read_bytes()
            new = strip_jpeg(data)
            Image.open(__import__("io").BytesIO(new)).load()          # must still decode
            if new != data:
                p.write_bytes(new)
        else:
            clean = Image.new(im.mode, im.size)
            clean.putdata(list(im.getdata()))
            clean.save(p)
    left = sum(has_metadata(p) for p in files)
    print(f"metadata stripped: {len(files)} images; images still carrying metadata: {left}")


def _dhash(im: Image.Image) -> np.ndarray:
    g = np.asarray(im.convert("L").resize((9, 8), Image.LANCZOS), dtype=np.float32)
    return (g[:, 1:] > g[:, :-1]).ravel()


def _ahash(im: Image.Image) -> np.ndarray:
    g = np.asarray(im.convert("L").resize((8, 8), Image.LANCZOS), dtype=np.float32)
    return (g > g.mean()).ravel()


def cmd_hash() -> None:
    files = images()
    h = {p.name: (_dhash(Image.open(p)), _ahash(Image.open(p))) for p in files}
    _write_candidates(h, itertools.combinations(sorted(h), 2), REAL / "duplicate_candidates.csv")
    print(f"{len(files)} images; see data/prescriptions/real/duplicate_candidates.csv")


def cmd_hash_v2() -> None:
    """Fresh images against each other and against every earlier image (printed, dev, excluded, duplicates)."""
    def key(p: Path) -> str:
        return p.relative_to(paths.ROOT / "data" / "prescriptions").as_posix()
    new = images(REAL_V2 / "printed")
    old = [p for f in (PRINTED, DEV, EXCLUDED, DUPES) if f.is_dir() for p in images(f)]
    h = {key(p): (_dhash(Image.open(p)), _ahash(Image.open(p))) for p in new + old}
    nk, ok = [key(p) for p in new], [key(p) for p in old]
    pairs = list(itertools.combinations(nk, 2)) + [(a, b) for a in nk for b in ok]
    n = _write_candidates(h, pairs, REAL_V2 / "duplicate_candidates.csv")
    print(f"{len(new)} fresh images compared with each other and with {len(old)} earlier images "
          f"({len(pairs)} pairs); {n} candidate pairs (distance <= {NEAR}/64): "
          "data/prescriptions/real_v2/duplicate_candidates.csv")


def _write_candidates(h: dict, pairs, out: Path) -> int:
    rows = []
    for a, b in pairs:
        d = int((h[a][0] != h[b][0]).sum())
        av = int((h[a][1] != h[b][1]).sum())
        if min(d, av) <= NEAR:
            rows.append({"image_a": a, "image_b": b, "dhash_distance": d, "ahash_distance": av})
    rows.sort(key=lambda r: (min(r["dhash_distance"], r["ahash_distance"]), r["image_a"]))
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image_a", "image_b", "dhash_distance", "ahash_distance"])
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def cmd_apply(duplicates: list[str], excluded: list[str] | None = None) -> None:
    excluded = excluded or []
    files = images()
    names = {p.name for p in files}
    missing = [d for d in duplicates + excluded if d not in names]
    if missing:
        raise SystemExit(f"not found in printed/: {missing}")
    DUPES.mkdir(parents=True, exist_ok=True)
    mapping = []
    for d in duplicates:
        shutil.move(str(PRINTED / d), str(DUPES / d))
        mapping.append({"original_name": d, "new_name": f"duplicates/{d}", "status": "duplicate"})
    if excluded:
        EXCLUDED.mkdir(parents=True, exist_ok=True)
    for d in excluded:
        shutil.move(str(PRINTED / d), str(EXCLUDED / d))
        mapping.append({"original_name": d, "new_name": f"excluded/{d}", "status": "excluded"})
    keep = [p for p in files if p.name not in set(duplicates) | set(excluded)]
    # two passes through temporary names, because new and old names overlap (rx_001.jpeg -> rx_001.jpg)
    tmp = []
    for i, p in enumerate(keep, 1):
        ext = ".jpg" if p.suffix.lower() in (".jpg", ".jpeg") else p.suffix.lower()
        t = p.with_name(f"__tmp_{i:03d}{ext}")
        p.rename(t)
        tmp.append((p.name, t, f"rx_{i:03d}{ext}"))
    for orig, t, new in tmp:
        t.rename(PRINTED / new)
        mapping.append({"original_name": orig, "new_name": f"printed/{new}", "status": "kept"})
    mapping.sort(key=lambda r: r["original_name"])
    with open(REAL / "file_mapping.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["original_name", "new_name", "status"])
        w.writeheader()
        w.writerows(mapping)
    print(f"moved {len(duplicates)} duplicates, {len(excluded)} excluded; renamed {len(keep)} images; data/prescriptions/real/file_mapping.csv")


def cmd_number_handwritten() -> None:
    mapping = list(csv.DictReader(open(REAL / "file_mapping.csv", encoding="utf-8")))
    done = {r["new_name"].split("/")[-1] for r in mapping if r["status"] == "handwritten"}
    used = [int(m.group(1)) for r in mapping if r["status"] in ("kept", "handwritten")   # not excluded/deleted
            and (m := re.search(r"rx_(\d{3})\.", r["new_name"]))]
    todo = [p for p in images(HANDWRITTEN) if p.name not in done]
    nxt = max(used, default=0) + 1
    for k, p in enumerate(todo):
        ext = ".jpg" if p.suffix.lower() in (".jpg", ".jpeg") else p.suffix.lower()
        t = p.with_name(f"__tmp_hw_{k:03d}{ext}")
        p.rename(t)
        todo[k] = (p.name, t, f"rx_{nxt + k:03d}{ext}")
    for orig, t, new in todo:
        t.rename(HANDWRITTEN / new)
        mapping.append({"original_name": f"handwritten/{orig}", "new_name": f"handwritten/{new}", "status": "handwritten"})
    with open(REAL / "file_mapping.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["original_name", "new_name", "status"])
        w.writeheader()
        w.writerows(mapping)
    print(f"numbered {len(todo)} handwritten images" + (f": rx_{nxt:03d}-rx_{nxt + len(todo) - 1:03d}" if todo else ""))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", choices=["real", "real_v2"], default="real",
                    help="real = the 39 (and handwritten/excluded); real_v2 = the fresh test set (strip and hash only)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("strip")
    sub.add_parser("hash")
    sub.add_parser("number-handwritten")
    a = sub.add_parser("apply")
    a.add_argument("--duplicates", default="", help="comma-separated file names confirmed as duplicates")
    a.add_argument("--exclude", default="", help="comma-separated file names that are not printed prescriptions")
    args = ap.parse_args()
    if args.set == "real_v2":
        if args.cmd == "strip":
            cmd_strip((REAL_V2 / "printed",))
        elif args.cmd == "hash":
            cmd_hash_v2()
        else:
            raise SystemExit("--set real_v2 supports only strip and hash (the fresh images are already numbered)")
    elif args.cmd == "strip":
        cmd_strip()
    elif args.cmd == "hash":
        cmd_hash()
    elif args.cmd == "number-handwritten":
        cmd_number_handwritten()
    else:
        split = lambda v: [d.strip() for d in v.split(",") if d.strip()]  # noqa: E731
        cmd_apply(split(args.duplicates), split(args.exclude))


if __name__ == "__main__":
    main()
