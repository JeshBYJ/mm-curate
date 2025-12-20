"""Text-level dedup via simhash.

For instruction data, the interesting duplicates are not exact matches —
they're samples with the same question stem and lightly-paraphrased
answers, or the same image annotated by multiple workers.

simhash is cheap (one hash per token, weighted sum) and reasonably
forgiving to word-level edits.
"""
from __future__ import annotations

import re
from typing import Iterable

from .base import register


_TOKENIZER = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKENIZER.findall(text)]


def _fhash(s: str) -> int:
    # Python hash is randomized per-process, which breaks reproducibility.
    # Use fnv-1a (32-bit).
    h = 0x811c9dc5
    for c in s.encode("utf-8"):
        h = ((h ^ c) * 0x01000193) & 0xFFFFFFFF
    return h


def simhash(tokens: Iterable[str], bits: int = 64) -> int:
    v = [0] * bits
    for t in tokens:
        h = _fhash(t)
        # fold 32-bit hashes up to `bits` by repetition
        hh = 0
        for _ in range(bits // 32):
            hh = (hh << 32) | h
        for i in range(bits):
            if (hh >> i) & 1:
                v[i] += 1
            else:
                v[i] -= 1
    out = 0
    for i, s in enumerate(v):
        if s > 0:
            out |= 1 << i
    return out


def _row_text(row: dict) -> str:
    parts = []
    for turn in row.get("conversations", []):
        parts.append(turn.get("value", ""))
    return "\n".join(parts)


@register("text_dedup")
class TextDedupFilter:
    """Drops rows whose concatenated turn text simhash-matches one seen earlier.

    Uses coarse buckets: the top `bucket_bits` bits of the simhash as a
    bucket key, then Hamming check within the bucket. Keeps memory flat
    per bucket without quadratic blowup on large datasets.
    """

    def __init__(
        self,
        hamming_threshold: int = 3,
        bucket_bits: int = 16,
        max_per_bucket: int = 50_000,
    ):
        self.hamming_threshold = hamming_threshold
        self.bucket_bits = bucket_bits
        # on 1M+ sample datasets, a single hot bucket can accumulate
        # hundreds of thousands of hashes, which makes the per-row scan
        # O(bucket_size). `max_per_bucket` triggers FIFO eviction once a
        # bucket grows past the limit; dedup quality drops a tiny bit but
        # memory stays bounded.
        self.max_per_bucket = max_per_bucket
        self._buckets: dict[int, list[int]] = {}
        self._dropped = 0
        self._seen = 0

    def __call__(self, row: dict) -> bool:
        text = _row_text(row).strip()
        if not text:
            return True
        toks = tokenize(text)
        # simhash on <5 tokens is pure noise -- collision rates jump to 30%+
        # because the weighted bit-sums are too sparse to disambiguate.
        # Fall back to exact string equality in that regime.
        if len(toks) < 5:
            key_short = (hash(text) & ((1 << 64) - 1))
            if key_short in self._buckets.get(-1, ()):
                self._dropped += 1
                return False
            self._buckets.setdefault(-1, []).append(key_short)
            self._seen += 1
            return True
        h = simhash(toks)
        key = h >> (64 - self.bucket_bits)
        bucket = self._buckets.setdefault(key, [])
        for s in bucket:
            if bin(h ^ s).count("1") <= self.hamming_threshold:
                self._dropped += 1
                return False
        bucket.append(h)
        if len(bucket) > self.max_per_bucket:
            # FIFO evict the oldest entry
            bucket.pop(0)
        self._seen += 1
        return True

    @property
    def stats(self) -> dict:
        return {"dropped": self._dropped, "kept": self._seen,
                "buckets": len(self._buckets)}
