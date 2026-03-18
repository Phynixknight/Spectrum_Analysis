#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compatibility module for legacy imports."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mcr_als_dashboard.als import *  # noqa: F401,F403
