"""NSFW image filter.

Uses NudeNet as a lightweight detector. Not a comprehensive moderation
solution -- think of it as catching the obvious stuff before it ever
reaches a human reviewer.
"""
from __future__ import annotations

from .base import register


@register("nsfw")
class NSFWFilter:
    def __init__(self, threshold: float = 0.85):
        self.threshold = threshold
        self._detector = None
        self._dropped = 0

    def _lazy_init(self):
        if self._detector is not None:
            return
        try:
            from nudenet import NudeDetector  # type: ignore
        except ImportError as e:
            raise ImportError("install nudenet to use the nsfw filter") from e
        self._detector = NudeDetector()

    def _score(self, image_path: str) -> float:
        self._lazy_init()
        detections = self._detector.detect(image_path)
        if not detections:
            return 0.0
        # NudeDetector returns per-region labels with a "score" in 0-1.
        # Take the max score over any explicit class.
        explicit = {"FEMALE_GENITALIA_EXPOSED", "MALE_GENITALIA_EXPOSED",
                    "ANUS_EXPOSED", "FEMALE_BREAST_EXPOSED"}
        return max((d["score"] for d in detections if d["class"] in explicit),
                   default=0.0)

    def __call__(self, row: dict) -> bool:
        imgs = row.get("images", [])
        if not imgs:
            return True
        try:
            s = self._score(imgs[0])
        except Exception:
            return True
        if s >= self.threshold:
            self._dropped += 1
            return False
        return True

    @property
    def stats(self) -> dict:
        return {"dropped": self._dropped, "threshold": self.threshold}
