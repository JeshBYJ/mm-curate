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
Supports both JSONL and Parquet. For parquet we stream in row groups so
memory stays flat there too.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Iterator


def _is_parquet(path: str | Path) -> bool:
    return str(path).endswith((".parquet", ".pq"))


def read_jsonl(path: str | Path) -> Iterator[dict]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def read_parquet(path: str | Path) -> Iterator[dict]:
    import pyarrow.parquet as pq  # type: ignore

    pf = pq.ParquetFile(str(path))
    for batch in pf.iter_batches(batch_size=10_000):
        for r in batch.to_pylist():
            yield r


def read_manifest(path: str | Path) -> Iterator[dict]:
    return read_parquet(path) if _is_parquet(path) else read_jsonl(path)


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    n = 0
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def write_parquet(path: str | Path, rows: Iterable[dict], chunk_size: int = 10_000) -> int:
    import pyarrow as pa  # type: ignore
    import pyarrow.parquet as pq  # type: ignore

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    writer = None
    buf: list[dict] = []
    n = 0

    def _flush():
        nonlocal writer
        if not buf:
            return
        tbl = pa.Table.from_pylist(buf)
        if writer is None:
            writer = pq.ParquetWriter(str(path), tbl.schema)
        writer.write_table(tbl)
        buf.clear()

    for r in rows:
        buf.append(r)
        n += 1
        if len(buf) >= chunk_size:
            _flush()
    _flush()
    if writer is not None:
        writer.close()
    return n


def write_manifest(path: str | Path, rows: Iterable[dict]) -> int:
    return write_parquet(path, rows) if _is_parquet(path) else write_jsonl(path, rows)


def count_lines(path: str | Path) -> int:
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for _ in f)
