"""CLI: `mmcurate run`, `mmcurate inspect`, `mmcurate filters`."""
from __future__ import annotations

import argparse
from pathlib import Path

from omegaconf import OmegaConf

from . import filters  # noqa: F401  — side-effect: populate registry
# Import each filter module so @register runs
from .filters import (  # noqa: F401
    image_hash, text_dedup, clip_quality, license, nsfw, hallucination,
)
from .filters.base import available as available_filters
from .pipeline import build_pipeline, run_pipeline
from .report import format_stats
from .utils import validate_filters_spec


def cmd_run(args):
    cfg = OmegaConf.load(args.config)
    # OmegaConf -> plain containers for validation
    spec = OmegaConf.to_container(cfg.filters, resolve=True)
    errs = validate_filters_spec(spec)  # type: ignore[arg-type]
    if errs:
        print("Config errors:")
        for e in errs:
            print(f"  - {e}")
        return 2
    pipe = build_pipeline(cfg.filters)
    if args.dry_run:
        print("pipeline: " + " -> ".join(f.name for f in pipe))
        return 0
    stats = run_pipeline(args.input, args.output, pipe)
    print(format_stats(stats))
    return 0


def cmd_filters(args):
    print("Available filters:")
    for name in available_filters():
        print(f"  - {name}")
    return 0


def cmd_inspect(args):
    from .io.manifest import read_jsonl
    for i, row in enumerate(read_jsonl(args.input)):
        if i >= args.n:
            break
        print(f"[{i}] id={row.get('id')} n_images={len(row.get('images', []))}")


def build_parser():
    p = argparse.ArgumentParser(prog="mmcurate")
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("run", help="Run a curation config against an input manifest")
    pr.add_argument("--config", type=Path, required=True)
    pr.add_argument("--input", type=Path, required=True)
    pr.add_argument("--output", type=Path, required=True)
    pr.add_argument("--dry-run", action="store_true",
                    help="print the pipeline without touching data")
    pr.add_argument("--rejection-log", type=Path, default=None,
                    help="dump up to K rejections per reason to this path")
    pr.add_argument("--rejection-k", type=int, default=200)
    pr.set_defaults(func=cmd_run)

    pf = sub.add_parser("filters", help="List registered filters")
    pf.set_defaults(func=cmd_filters)

    pi = sub.add_parser("inspect", help="Peek at the first N rows of a manifest")
    pi.add_argument("--input", type=Path, required=True)
    pi.add_argument("-n", type=int, default=5)
    pi.set_defaults(func=cmd_inspect)

    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
