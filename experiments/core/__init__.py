"""Shared by every module. Importing it makes the application importable as `app`."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if (ROOT.parent / 'app/core/runner.py').is_file() and str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))
