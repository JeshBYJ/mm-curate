"""Pipeline runner: applies a chain of filters to a streaming manifest.

Filters are stateful and order-sensitive. Rows flow through in a single
pass; the first filter to reject a row wins (the rejection reason is
recorded for the report).
"""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

from .filters.base import Filter, build
from .io.manifest import read_manifest, write_manifest


@dataclass
class RunStats:
    n_in: int = 0
    n_out: int = 0
    rejections: Counter = field(default_factory=Counter)
    wall_seconds: float = 0.0
    per_filter: dict = field(default_factory=dict)

    @property
    def retention(self) -> float:
        return 0.0 if self.n_in == 0 else self.n_out / self.n_in


def _iter_with_progress(rows: Iterable[dict], log_every: int = 10_000) -> Iterator[dict]:
    t0 = time.time()
    for i, r in enumerate(rows, 1):
        yield r
        if i % log_every == 0:
            rate = i / (time.time() - t0 + 1e-9)
            print(f"[{i:>9,} rows] {rate:,.0f} row/s")


def run_pipeline(input_path: Path, output_path: Path, filters: list[Filter]) -> RunStats:
    stats = RunStats()
    t0 = time.time()

    def _gen():
        for row in _iter_with_progress(read_manifest(input_path)):
            stats.n_in += 1
            for f in filters:
                if not f(row):
                    stats.rejections[f.name] += 1
                    break
            else:
                stats.n_out += 1
                yield row

    stats.n_out = write_manifest(output_path, _gen())
    stats.wall_seconds = time.time() - t0
    stats.per_filter = {f.name: f.stats for f in filters}
    return stats


def build_pipeline(spec: list[dict]) -> list[Filter]:
    """spec: list of {name: ..., args: ...} entries from a config file."""
    out: list[Filter] = []
    for entry in spec:
        name = entry["name"]
        args = entry.get("args", {}) or {}
        out.append(build(name, **args))
    return out
