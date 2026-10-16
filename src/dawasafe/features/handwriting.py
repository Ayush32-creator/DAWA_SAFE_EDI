"""Handwriting look-alike similarity (feature group D).

A weighted edit distance in which letter groups that are easily confused in
handwriting (and in OCR of poor prints) cost less to substitute:

    single letters:  a~o, u~v, n~h, i~l, e~c, g~q, 1~l
    two-for-one:     rn~m, cl~d   (e.g. "Arnox" vs "Amox")

Ordinary insertions, deletions and substitutions cost 1; confusable
substitutions cost CONFUSABLE_COST. The similarity is
    hw_sim = 1 - distance / max(len_a, len_b)   (1.0 for two empty strings)

The dynamic program is compiled with numba and run in parallel over many
pairs at once; strings are passed as one uint8 buffer plus offsets, so no
per-pair Python objects are created.
"""
from __future__ import annotations

import numba
import numpy as np

CONFUSABLE_COST = 0.4
SINGLE_PAIRS = [("a", "o"), ("u", "v"), ("n", "h"), ("i", "l"), ("e", "c"), ("g", "q"), ("1", "l")]
DOUBLE_PAIRS = [("rn", "m"), ("cl", "d")]   # two characters in one string ~ one in the other


def _sub_matrix() -> np.ndarray:
    m = np.ones((256, 256), dtype=np.float32)
    np.fill_diagonal(m, 0.0)
    for x, y in SINGLE_PAIRS:
        m[ord(x), ord(y)] = m[ord(y), ord(x)] = CONFUSABLE_COST
    return m


SUB = _sub_matrix()
DOUBLES = np.array([[ord(p[0]), ord(p[1]), ord(q)] for p, q in DOUBLE_PAIRS], dtype=np.uint8)


@numba.njit(cache=True)
def _dist(a, b, sub, doubles, dcost):
    n, m = len(a), len(b)
    d = np.empty((n + 1, m + 1), dtype=np.float32)
    for i in range(n + 1):
        d[i, 0] = i
    for j in range(m + 1):
        d[0, j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best = min(d[i - 1, j] + 1.0, d[i, j - 1] + 1.0, d[i - 1, j - 1] + sub[a[i - 1], b[j - 1]])
            for k in range(doubles.shape[0]):
                x0, x1, y = doubles[k, 0], doubles[k, 1], doubles[k, 2]
                if i >= 2 and a[i - 2] == x0 and a[i - 1] == x1 and b[j - 1] == y:
                    best = min(best, d[i - 2, j - 1] + dcost)
                if j >= 2 and b[j - 2] == x0 and b[j - 1] == x1 and a[i - 1] == y:
                    best = min(best, d[i - 1, j - 2] + dcost)
            d[i, j] = best
    return d[n, m]


@numba.njit(parallel=True, cache=True)
def _batch(buf, offs, ia, ib, sub, doubles, dcost):
    out = np.empty(len(ia), dtype=np.float32)
    for p in numba.prange(len(ia)):
        a = buf[offs[ia[p]]:offs[ia[p] + 1]]
        b = buf[offs[ib[p]]:offs[ib[p] + 1]]
        mx = max(len(a), len(b))
        out[p] = 1.0 if mx == 0 else 1.0 - _dist(a, b, sub, doubles, dcost) / mx
    return out


def encode(strings) -> tuple[np.ndarray, np.ndarray]:
    """Pack strings into one uint8 buffer + offsets (non-ASCII characters become '?')."""
    raw = [s.encode("ascii", "replace") for s in strings]
    offs = np.zeros(len(raw) + 1, dtype=np.int64)
    offs[1:] = np.cumsum([len(r) for r in raw])
    buf = np.frombuffer(b"".join(raw), dtype=np.uint8) if offs[-1] else np.zeros(0, dtype=np.uint8)
    return buf, offs


def hw_similarity_ids(buf: np.ndarray, offs: np.ndarray, ia: np.ndarray, ib: np.ndarray) -> np.ndarray:
    """Handwriting similarity for pairs given as row ids into an encoded string table."""
    return _batch(buf, offs, np.asarray(ia, dtype=np.int64), np.asarray(ib, dtype=np.int64),
                  SUB, DOUBLES, np.float32(CONFUSABLE_COST))


def hw_similarity(a: str, b: str) -> float:
    """Handwriting similarity of two strings (convenience wrapper for tests and the app)."""
    buf, offs = encode([a, b])
    return float(hw_similarity_ids(buf, offs, np.array([0]), np.array([1]))[0])
