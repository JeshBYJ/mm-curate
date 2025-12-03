"""Image-level dedup via perceptual hashing.

We use pHash by default — it's robust to resizes, jpeg artifacts, and
mild crops. For each image we compute a 64-bit phash, then any two images
within `hamming_threshold` bits are considered duplicates.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

from .base import register


def phash_image(path: str | Path) -> int:
    """Compute 64-bit pHash. Returns an int for easy set-membership."""
    from PIL import Image
    import imagehash

    with Image.open(path) as im:
        im = im.convert("RGB")
        h = imagehash.phash(im, hash_size=8)
    # imagehash returns an ImageHash; convert the underlying array to an int
    bits = 0
    for b in h.hash.flatten().tolist():
        bits = (bits << 1) | int(bool(b))
    return bits


def phash_images_threaded(paths: list[str | Path], max_workers: int = 8) -> list[int | None]:
    """Parallel pHash: I/O + JPEG decode dominate, so threads help a lot.

    Returns None for any path that failed to decode.
    """
    from concurrent.futures import ThreadPoolExecutor

    def _one(p):
        try:
            return phash_image(p)
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        return list(ex.map(_one, paths))


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


@register("image_dedup")
class ImageDedupFilter:
    """Drops samples whose primary image is a near-duplicate of one seen earlier.

    Keeps the FIRST occurrence. For multi-image samples we hash only the
    first image — this is a deliberate approximation; deduping the full
    tuple is much slower and rarely catches anything extra in practice.
    """

    def __init__(self, hamming_threshold: int = 4):
        self.hamming_threshold = hamming_threshold
        self._seen: set[tuple[int, ...]] = set()
        self._dropped = 0

    def __call__(self, row: dict) -> bool:
        imgs = row.get("images", [])
        if not imgs:
            return True

        # multi-image samples (LLaVA-NeXT, Mantis, etc): dedup by the full
        # tuple of phashes. Cost is linear in the number of images and
        # catches the common case of "same deck of photos, different order".
        hashes = []
        for p in imgs:
            try:
                hashes.append(phash_image(p))
            except Exception:
                return True
        key = tuple(sorted(hashes))

        if key in self._seen:
            self._dropped += 1
            return False
        if self.hamming_threshold > 0 and len(key) == 1:
            for s in self._seen:
                if len(s) == 1 and hamming(key[0], s[0]) <= self.hamming_threshold:
                    self._dropped += 1
                    return False
        self._seen.add(key)
        return True

    @property
    def stats(self) -> dict:
        return {"dropped": self._dropped, "seen": len(self._seen)}
