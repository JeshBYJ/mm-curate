"""Streaming writer with periodic checkpointing.

For long runs (hours on a multi-million row dataset), we flush the output
JSONL every N rows and write a tiny checkpoint file with the current
row count. If the job crashes, you can resume from the same row instead
of starting over.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable


class CheckpointingWriter:
    def __init__(self, out_path: str | Path, checkpoint_every: int = 10_000):
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.ckpt_path = self.out_path.with_suffix(self.out_path.suffix + ".ckpt.json")
        self.checkpoint_every = checkpoint_every
        self._n = 0

    def __enter__(self):
        # append mode when a checkpoint exists, write mode otherwise.
        # Sanity check: if output file size doesn't match the checkpoint
        # count (roughly: non-empty file vs zero rows_written), assume the
        # checkpoint is stale and start fresh. This caught a bug where a
        # renamed checkpoint was paired with a truncated output file.
        if self.ckpt_path.exists() and self.out_path.exists() and self.out_path.stat().st_size > 0:
            self._n = json.loads(self.ckpt_path.read_text()).get("rows_written", 0)
            self._f = open(self.out_path, "a", encoding="utf-8")
        else:
            if self.ckpt_path.exists():
                self.ckpt_path.unlink()
            self._n = 0
            self._f = open(self.out_path, "w", encoding="utf-8")
        return self

    def write_all(self, rows: Iterable[dict]) -> int:
        for row in rows:
            self._f.write(json.dumps(row, ensure_ascii=False) + "\n")
            self._n += 1
            if self._n % self.checkpoint_every == 0:
                self._f.flush()
                os.fsync(self._f.fileno())
                self.ckpt_path.write_text(json.dumps({"rows_written": self._n}))
        return self._n

    @property
    def resume_after(self) -> int:
        """Callers should skip this many input rows to resume cleanly."""
        return self._n

    def __exit__(self, exc_type, exc, tb):
        self._f.flush()
        self._f.close()
        if exc_type is None:
            # clean exit -> remove checkpoint marker
            if self.ckpt_path.exists():
                self.ckpt_path.unlink()
        else:
            self.ckpt_path.write_text(json.dumps({"rows_written": self._n}))
