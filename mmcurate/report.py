"""Pretty-print a RunStats summary."""
from __future__ import annotations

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
    lines.append("=" * 60)
    return "\n".join(lines)
