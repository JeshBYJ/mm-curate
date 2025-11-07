"""Hallucination-prone-sample detection.

Heuristic filter targeting the common failure mode where GPT-generated
annotations confidently assert things not visible in the image.

Two signals:
1. Lexicon hits — words/phrases that empirically correlate with hallucinated
   outputs (e.g. 'in the background of the scene', 'appears to be holding',
   proper-noun strings that aren't derivable from the image alone).
2. Long-answer penalty — disproportionately long answers on short prompts.
   Purely length-based but catches a surprising amount of padding.

This filter is a signal, not a verdict. Drops should be audited periodically.
"""
from __future__ import annotations

from .base import register


DEFAULT_TRIGGERS = [
    # template phrases in long GPT-written captions; very strong signal
    "appears to be holding",
    "in the background of the scene",
    "gives off a sense of",
    "evokes a feeling of",
    "one can assume that",
    "it is plausible that",
    # named entities that rarely ground to the image
    "the famous",
    "the iconic",
    "the world's most",
]


def _assistant_text(row: dict) -> str:
    parts = []
    for turn in row.get("conversations", []):
        role = turn.get("from", turn.get("role", ""))
        if role in ("gpt", "assistant"):
            parts.append(turn.get("value", "") or turn.get("content", ""))
    return "\n".join(parts)


def _user_text(row: dict) -> str:
    parts = []
    for turn in row.get("conversations", []):
        role = turn.get("from", turn.get("role", ""))
        if role in ("human", "user"):
            parts.append(turn.get("value", "") or turn.get("content", ""))
    return "\n".join(parts)


@register("hallucination_guard")
class HallucinationGuard:
    def __init__(
        self,
        triggers: list[str] | None = None,
        vocab_path: str | None = None,
        length_ratio: float = 30.0,
    ):
        vocab: list[str] = list(triggers) if triggers else []
        if vocab_path:
            from pathlib import Path

            vocab.extend(p.strip() for p in Path(vocab_path).read_text().splitlines() if p.strip())
        if not vocab:
            vocab = list(DEFAULT_TRIGGERS)
        self.triggers = [t.lower() for t in vocab]
        self.length_ratio = length_ratio
        self._dropped = 0
        self._hits = {"trigger": 0, "length": 0}

    def __call__(self, row: dict) -> bool:
        ans = _assistant_text(row)
        if not ans:
            return True
        ans_low = ans.lower()
        for t in self.triggers:
            if t in ans_low:
                self._dropped += 1
                self._hits["trigger"] += 1
                return False
        user_len = max(len(_user_text(row)), 1)
        if len(ans) / user_len > self.length_ratio:
            self._dropped += 1
            self._hits["length"] += 1
            return False
        return True

    @property
    def stats(self) -> dict:
        return {"dropped": self._dropped, "by_reason": dict(self._hits)}
