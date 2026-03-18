#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compatibility entrypoint for analyze script from project root."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mcr_als_dashboard.analyze_titration import main


if __name__ == "__main__":
    main()
