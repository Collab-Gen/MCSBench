#!/usr/bin/env python3
"""Validate the benchmark and its local screenshots."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcs_bench.validator import main


if __name__ == "__main__":
    raise SystemExit(main())
