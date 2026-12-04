#!/usr/bin/env python3
"""Run the Core81 trajectory evaluation from a source checkout."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcs_bench.runner import main

if __name__ == "__main__":
    main()
