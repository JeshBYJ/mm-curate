#!/usr/bin/env python
"""Walk a rejection-log file and print a digest per filter.

Useful for the 'which filter is eating my data' question.

    python scripts/inspect_rejected.py --log out/rejections.jsonl
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict, Counter
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log", type=Path, required=True)
    p.add_argument("--examples-per-reason", type=int, default=3)
    args = p.parse_args()

    by_reason = defaultdict(list)
    counts = Counter()

    for line in args.log.read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        reason = d["reason"]
        counts[reason] += 1
        if len(by_reason[reason]) < args.examples_per_reason:
            by_reason[reason].append(d["row"])

    total = sum(counts.values())
    print(f"Total rejections in log: {total:,}\n")

    for reason, cnt in counts.most_common():
        print(f"=== {reason} ({cnt:,}, {cnt/total:.1%}) ===")
        for ex in by_reason[reason]:
            uid = ex.get("id", "?")
            imgs = ex.get("images", [])
            first_text = ""
            for turn in ex.get("conversations", []):
                if turn.get("from") in ("human", "user"):
                    first_text = (turn.get("value") or "")[:120]
                    break
            print(f"  [{uid}] images={len(imgs)}  q={first_text!r}")
        print()


if __name__ == "__main__":
    main()
