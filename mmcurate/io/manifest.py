"""Read/write curation manifests.

A manifest is one row per training sample. Minimal schema:

    {
      "id": "...",                   # unique sample id
      "images": ["path1", "path2"],  # list of local paths or urls
      "conversations": [...],         # LLaVA-style turns
      "source": "coco/llava-v1.5",   # origin dataset (for licensing)
      "meta": {...}                   # anything extra
    }

We stream line-by-line so memory stays flat regardless of dataset size.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Iterator


def read_jsonl(path: str | Path) -> Iterator[dict]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    n = 0
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def count_lines(path: str | Path) -> int:
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for _ in f)
