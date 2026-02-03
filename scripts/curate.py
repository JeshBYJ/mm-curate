#!/usr/bin/env python
"""Thin wrapper around `mmcurate run` for use without installing as a script."""
import sys

from mmcurate.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["run"] + sys.argv[1:]))
