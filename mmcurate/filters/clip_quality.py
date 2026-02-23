"""Image-text CLIP similarity filter.

Drops samples where the image and the first-turn text have CLIP similarity
below a threshold. This is the simplest 'is this instruction even about
the image' signal; for well-aligned data like COCO captions it's a blunt
tool, but on scraped alt-text it cuts a lot of noise.
"""
from __future__ import annotations

from typing import Optional

from .base import register


def _first_user_text(row: dict) -> str:
    for turn in row.get("conversations", []):
        if turn.get("from") == "human" or turn.get("role") == "user":
            return turn.get("value", "") or turn.get("content", "")
    return ""


@register("clip_quality")
class CLIPQualityFilter:
    def __init__(self, threshold: float = 0.20, model_name: str = "ViT-B-32",
                 pretrained: str = "laion2b_s34b_b79k", device: Optional[str] = None,
                 batch_size: int = 32):
        self.threshold = threshold
        self.batch_size = batch_size
        self._device = device
        self._model = None
        self._preprocess = None
        self._tokenizer = None
        self._model_name = model_name
        self._pretrained = pretrained
        self._dropped = 0
        self._kept = 0

    def _lazy_init(self):
        if self._model is not None:
            return
        import open_clip  # type: ignore
        import torch

        device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        model, _, preprocess = open_clip.create_model_and_transforms(
            self._model_name, pretrained=self._pretrained
        )
        self._model = model.to(device).eval()
        self._preprocess = preprocess
        self._tokenizer = open_clip.get_tokenizer(self._model_name)
        self._device = device

    def _score(self, image_path: str, text: str) -> float:
        import torch
        from PIL import Image

        self._lazy_init()
        with Image.open(image_path) as im:
            # Grayscale and mode-P images need explicit conversion; open_clip
            # preprocess assumes 3-channel RGB and silently produces NaNs
            # otherwise.
            im = im.convert("RGB") if im.mode != "RGB" else im
            img_in = self._preprocess(im).unsqueeze(0).to(self._device)
        tok = self._tokenizer([text[:256]]).to(self._device)
        with torch.no_grad():
            img_f = self._model.encode_image(img_in)
            txt_f = self._model.encode_text(tok)
            img_f = img_f / img_f.norm(dim=-1, keepdim=True)
            txt_f = txt_f / txt_f.norm(dim=-1, keepdim=True)
            sim = (img_f @ txt_f.T).item()
        return sim

    def __call__(self, row: dict) -> bool:
        imgs = row.get("images", [])
        text = _first_user_text(row)
        if not imgs or not text:
            return True
        try:
            s = self._score(imgs[0], text)
        except Exception:
            # broken image / unsupported format -> let earlier filters catch
            return True
        if s < self.threshold:
            self._dropped += 1
            row.setdefault("_scores", {})["clip"] = s
            return False
        self._kept += 1
        return True

    @property
    def stats(self) -> dict:
        return {"dropped": self._dropped, "kept": self._kept,
                "threshold": self.threshold}
