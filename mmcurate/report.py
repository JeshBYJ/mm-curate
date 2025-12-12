"""Pretty-print a RunStats summary + utilities for dropped-row inspection."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from .pipeline import RunStats


def format_stats(stats: RunStats) -> str:
    lines = []
    lines.append("=" * 60)
    lines.append(f"input rows     : {stats.n_in:>10,}")
    lines.append(f"output rows    : {stats.n_out:>10,}")
    lines.append(f"retention      : {stats.retention:>10.2%}")
    lines.append(f"wall time      : {stats.wall_seconds:>10.1f} s")
    if stats.wall_seconds > 0:
        lines.append(f"throughput     : {stats.n_in / stats.wall_seconds:>10,.0f} rows/s")
    lines.append("")
    lines.append("Rejections by filter:")
    total = sum(stats.rejections.values()) or 1
    for name, cnt in stats.rejections.most_common():
        share = cnt / total
        lines.append(f"  {name:<22} {cnt:>9,}  ({share:>6.1%})")
    lines.append("")
    lines.append("Per-filter stats:")
    for fname, s in stats.per_filter.items():
        lines.append(f"  {fname}: {s}")
    lines.append("=" * 60)
    return "\n".join(lines)


def write_rejection_log(
    rejected: Iterable[tuple[str, dict]],
    path: str | Path,
    top_k: int | None = 200,
) -> int:
    """Dump up to `top_k` rejected rows (per reason) for manual inspection.

    `rejected` yields (filter_name, row) pairs.
    """
    seen: dict[str, int] = {}
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out, "w", encoding="utf-8") as f:
        for name, row in rejected:
            if top_k is not None and seen.get(name, 0) >= top_k:
                continue
            seen[name] = seen.get(name, 0) + 1
            f.write(json.dumps({"reason": name, "row": row}, ensure_ascii=False) + "\n")
            n += 1
    return n
