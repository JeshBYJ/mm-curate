"""Lightweight config validation (without making pydantic a hard dep)."""
from __future__ import annotations

from typing import Any


_SCHEMA: dict[str, dict[str, type]] = {
    "image_dedup":        {"hamming_threshold": int},
    "text_dedup":         {"hamming_threshold": int, "bucket_bits": int,
                           "max_per_bucket": int},
    "clip_quality":       {"threshold": float, "model_name": str,
                           "pretrained": str, "batch_size": int},
    "license_check":      {"deny_patterns": list},
    "nsfw":               {"threshold": float},
    "hallucination_guard": {"triggers": list, "vocab_path": str,
                            "length_ratio": float},
}


def validate_filters_spec(spec: list[dict]) -> list[str]:
    """Return a list of error strings; empty list means the config is OK."""
    errs: list[str] = []
    if not isinstance(spec, list):
        return ["`filters` must be a list"]
    for i, entry in enumerate(spec):
        if not isinstance(entry, dict) or "name" not in entry:
            errs.append(f"[{i}] entry must be a dict with a `name` key")
            continue
        name = entry["name"]
        if name not in _SCHEMA:
            errs.append(f"[{i}] unknown filter: {name}")
            continue
        args = entry.get("args") or {}
        for k, v in args.items():
            expected = _SCHEMA[name].get(k)
            if expected is None:
                errs.append(f"[{i}] {name}: unknown arg `{k}`")
            elif not isinstance(v, expected):
                # allow int where float is expected
                if expected is float and isinstance(v, int):
                    continue
                errs.append(
                    f"[{i}] {name}: arg `{k}` expected {expected.__name__}, got {type(v).__name__}"
                )
    return errs
