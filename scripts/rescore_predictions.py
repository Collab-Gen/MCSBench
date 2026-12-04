#!/usr/bin/env python3
"""Score saved Core81 predictions from a source checkout."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcs_bench.rescore import main

if __name__ == "__main__":
    main()
