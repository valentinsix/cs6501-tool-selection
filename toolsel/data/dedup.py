"""Near-duplicate detection with MinHash + LSH over word shingles (no extra dependencies)."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict

_WORD_RE = re.compile(r"[a-z0-9]+")
_MASK = (1 << 64) - 1


def normalize(text: str) -> str:
    return " ".join(_WORD_RE.findall(text.lower()))


def shingles(text: str, n: int = 3) -> set[str]:
    words = _WORD_RE.findall(text.lower())
    if len(words) < n:
        return {" ".join(words)}
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / max(1, len(a | b))


class MinHashIndex:
    """Index texts; query returns stored keys whose shingle Jaccard >= threshold."""

    def __init__(self, num_perm: int = 64, bands: int = 16, ngram: int = 3):
        assert num_perm % bands == 0
        self.num_perm, self.bands, self.rows, self.ngram = num_perm, bands, num_perm // bands, ngram
        self.buckets: list[dict] = [defaultdict(list) for _ in range(bands)]
        self.sets: dict = {}

    def _signature(self, sh: set[str]) -> list[int]:
        sig = [_MASK] * self.num_perm
        for s in sh:
            h = int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")
            for i in range(self.num_perm):
                # cheap universal-hash family derived from one base hash
                v = (h * (2 * i + 1) + i * 0x9E3779B97F4A7C15) & _MASK
                if v < sig[i]:
                    sig[i] = v
        return sig

    def _bands(self, sig):
        return [tuple(sig[b * self.rows:(b + 1) * self.rows]) for b in range(self.bands)]

    def add(self, key, text: str) -> None:
        sh = shingles(text, self.ngram)
        self.sets[key] = sh
        for b, band in enumerate(self._bands(self._signature(sh))):
            self.buckets[b][band].append(key)

    def query(self, text: str, threshold: float) -> list:
        sh = shingles(text, self.ngram)
        cands = set()
        for b, band in enumerate(self._bands(self._signature(sh))):
            cands.update(self.buckets[b].get(band, ()))
        return [k for k in cands if jaccard(sh, self.sets[k]) >= threshold]


def word_ngrams(text: str, n: int) -> set[str]:
    words = _WORD_RE.findall(text.lower())
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}
