"""Load the FY2022/FY2023 firm universes and the 2024 pipeline's report URLs into the manifest.

    python -m esg_rag.seed

Safe to re-run: existing rows are left untouched.
"""

import csv
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path

from esg_rag.config import LEGACY_DIR, MANIFEST_PATH
from esg_rag.manifest import connect
from esg_rag.status import print_status

FISCAL_YEAR = 2023  # the year the legacy URLs were searched for
# The CSV is the FY2022 constituent list. It is also our FY2023 proxy, and the
# FY2022 universe exists because many "2023" reports cover 2022 data (verify
# assigns each report to the year it covers).
UNIVERSE_YEARS = (2022, 2023)
SOURCE = "legacy_2024"
UNIVERSE_CSV = "List of Companies_raw(2022).csv"
# (file, url column, firm-name column)
LEGACY_URL_FILES = [
    ("extracted_energy_transition_data.csv", "file_name", "Firm_name"),
    ("extracted_energy_transition_data2.csv", "file_name", "Firm_name"),
    ("extracted_energy_transition_data3.csv", "file_name", "Firm_name"),
    ("filtered_firms_not_processed.csv", "Final_pdf", "Company Name"),
]

# Extracted_Text cells hold whole reports and exceed the default field limit.
csv.field_size_limit(sys.maxsize)


def read_universe(path: Path) -> list[tuple[str, str, str]]:
    """Return (firm_id, name, sp_index) rows. IDs are zero-padded GVKEYs."""
    with path.open(newline="", encoding="utf-8") as f:
        return [
            (r["Company ID Number"].strip().zfill(6), r["Company Name"].strip(), r["S&P Index"].strip())
            for r in csv.DictReader(f)
        ]


def legacy_urls(rows: Iterable[dict[str, str]], url_col: str, name_col: str) -> Iterator[tuple[str, str]]:
    """Yield (firm name, url) pairs.

    Skips the header rows that appended writes left in the middle of the
    extraction CSVs (their Year cell is the literal string "Year").
    """
    for r in rows:
        if not (r.get("Year") or "").strip().isdigit():
            continue
        url = (r.get(url_col) or "").strip()
        if url.startswith(("http://", "https://")):
            yield (r.get(name_col) or "").strip(), url


def main() -> None:
    conn = connect(MANIFEST_PATH)
    universe = read_universe(LEGACY_DIR / UNIVERSE_CSV)
    ids_by_name = {name: firm_id for firm_id, name, _ in universe}

    pairs: set[tuple[str, str]] = set()
    for filename, url_col, name_col in LEGACY_URL_FILES:
        with (LEGACY_DIR / filename).open(newline="", encoding="utf-8", errors="replace") as f:
            pairs.update(legacy_urls(csv.DictReader(f), url_col, name_col))

    unmatched = sorted({name for name, _ in pairs if name not in ids_by_name})
    if unmatched:
        print(f"{len(unmatched)} firm names not in the universe, skipped: {unmatched[:10]}")

    with conn:
        conn.executemany(
            "INSERT OR IGNORE INTO firms (firm_id, fiscal_year, name, sp_index) VALUES (?, ?, ?, ?)",
            [(firm_id, year, name, index) for year in UNIVERSE_YEARS for firm_id, name, index in universe],
        )
        conn.executemany(
            "INSERT OR IGNORE INTO candidates (firm_id, fiscal_year, url, source) VALUES (?, ?, ?, ?)",
            [(ids_by_name[name], FISCAL_YEAR, url, SOURCE) for name, url in pairs if name in ids_by_name],
        )
    print_status(conn)


if __name__ == "__main__":
    main()
