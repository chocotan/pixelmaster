#!/usr/bin/env python3
"""Compatibility wrapper: package a Linux x64 PixelMaster desktop bundle."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().with_name("package-desktop.py")

if __name__ == "__main__":
    raise SystemExit(subprocess.call([sys.executable, str(SCRIPT), "--platform", "linux", *sys.argv[1:]]))
