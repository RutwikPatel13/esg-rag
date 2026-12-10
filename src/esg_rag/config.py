"""Filesystem locations. Set ESG_RAG_DATA to keep data on an external drive."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# The 2024 notebooks and their CSV/XLSX outputs, read-only input for seeding.
LEGACY_DIR = PROJECT_ROOT.parent / "RP"
DATA_DIR = Path(os.environ.get("ESG_RAG_DATA", PROJECT_ROOT / "data"))
MANIFEST_PATH = DATA_DIR / "manifest.sqlite"
