"""License-conflict detection.

Drops samples whose image source is on a deny-list of commercial stock
providers. This isn't a lawyer — it's a cheap pre-filter so the obviously
problematic stuff never makes it into training. Always audit the retained
set before releasing a model trained on it.
"""
from __future__ import annotations

from .base import register

DEFAULT_DENY = [
    "shutterstock.com",
    "gettyimages.com",
    "gettyimages.",
    "istockphoto.com",
    "alamy.com",
    "stock.adobe.com",
    "dreamstime.com",
    "500px.com/photo/",  # individual photo pages; stock ecosystem
    "depositphotos.com",
]


@register("license_check")
class LicenseCheckFilter:
    def __init__(self, deny_patterns: list[str] | None = None):
        self.deny = [s.lower() for s in (deny_patterns or DEFAULT_DENY)]
        self._dropped = 0
        self._hits: dict[str, int] = {}

    def _row_urls(self, row: dict) -> list[str]:
        urls = []
        for field in ("images", "image_urls", "urls"):
            v = row.get(field)
            if isinstance(v, list):
                urls.extend(v)
            elif isinstance(v, str):
                urls.append(v)
        # sometimes the upstream manifest keeps the original source url in
        # meta.source_url -- we want to check that too
        meta = row.get("meta", {}) or {}
        if isinstance(meta.get("source_url"), str):
            urls.append(meta["source_url"])
        return urls

    def __call__(self, row: dict) -> bool:
        for u in self._row_urls(row):
            u = u.lower()
            for pat in self.deny:
                if pat in u:
                    self._dropped += 1
                    self._hits[pat] = self._hits.get(pat, 0) + 1
                    return False
        return True

    @property
    def stats(self) -> dict:
        return {"dropped": self._dropped, "by_pattern": dict(self._hits)}
