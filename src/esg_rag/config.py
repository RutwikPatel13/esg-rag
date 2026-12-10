"""Filesystem locations. Set ESG_RAG_DATA to keep data on an external drive."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# The 2024 notebooks and their CSV/XLSX outputs, read-only input for seeding.
# The 2024 notebooks' CSVs (only seed reads them). The repo no longer sits next
# to them, so point ESG_RAG_LEGACY_DIR at ".../Energy Transition Initiative/RP".
LEGACY_DIR = Path(os.environ.get("ESG_RAG_LEGACY_DIR", PROJECT_ROOT.parent / "RP"))
DATA_DIR = Path(os.environ.get("ESG_RAG_DATA", PROJECT_ROOT / "data"))
MANIFEST_PATH = DATA_DIR / "manifest.sqlite"
