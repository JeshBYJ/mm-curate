# Writing a filter

A filter is a callable that takes one manifest row and returns `True` to
keep it or `False` to drop it. It can hold state across rows and should
expose a `.stats` dict for the final report.

## Minimal skeleton

```python
from mmcurate.filters.base import register


@register("my_filter")
class MyFilter:
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self._dropped = 0
        self._kept = 0

    def __call__(self, row: dict) -> bool:
        # compute some score...
        score = self._score(row)
        if score < self.threshold:
            self._dropped += 1
            return False
        self._kept += 1
        return True

    def _score(self, row: dict) -> float:
        ...

    @property
    def stats(self) -> dict:
        return {"dropped": self._dropped, "kept": self._kept,
                "threshold": self.threshold}
```

Add your module import to `mmcurate/cli.py` so `@register` runs at
import time, and it's now usable from configs:

```yaml
filters:
  - name: my_filter
    args: { threshold: 0.7 }
```

## Design guidelines

- **One concern per filter.** If you're tempted to combine dedup + quality
  into one filter, resist. Separate filters make the rejection report
  informative and make strict/default recipes easy to mix and match.
- **Fail open, not closed.** When a row can't be processed (broken image,
  missing field), return `True`. Let another filter catch it explicitly.
  A filter that silently drops rows it doesn't understand is a footgun.
- **Lazy-load heavy dependencies.** `torch`, `open_clip`, `nudenet` —
  put their imports inside methods, not at module top, so the core
  package stays cheap to import.
- **Keep state bounded.** If your filter accumulates a set/dict, think
  about what happens at 10M rows. `text_dedup` uses bucketed hashes with
  FIFO eviction; do something similar.

## Testing

Drop a `tests/test_my_filter.py` next to the existing ones. Focus on:

- exact-match behavior on known inputs
- edge cases (empty input, missing field, unreadable image)
- that `.stats` reports sane numbers after a few calls
