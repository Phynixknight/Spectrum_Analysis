#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compatibility entrypoint for local run from project root."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mcr_als_dashboard.app import app


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5050, debug=True)
