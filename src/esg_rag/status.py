"""Print a summary of the manifest.

    python -m esg_rag.status
"""

import sqlite3

from esg_rag.config import DATA_DIR, MANIFEST_PATH
from esg_rag.manifest import connect


def print_status(conn: sqlite3.Connection) -> None:
    for year, firms, with_url in conn.execute(
        """
        SELECT f.fiscal_year, COUNT(*), COUNT(c.firm_id)
        FROM firms f
        LEFT JOIN (SELECT DISTINCT firm_id, fiscal_year FROM candidates) c
          ON c.firm_id = f.firm_id AND c.fiscal_year = f.fiscal_year
        GROUP BY f.fiscal_year
        """
    ):
        print(f"FY{year}: {firms} firms, {with_url} with at least one candidate URL")

    shared = conn.execute(
        "SELECT COUNT(*) FROM (SELECT url FROM candidates GROUP BY url HAVING COUNT(DISTINCT firm_id) > 1)"
    ).fetchone()[0]
    print(f"URLs claimed by more than one firm: {shared}")

    # One row per distinct URL, so shared URLs are counted (and sized) once.
    rows = conn.execute(
        """
        SELECT status, COUNT(*) AS urls, SUM(content_length) AS bytes, COUNT(content_length) AS sized
        FROM (SELECT url, MAX(status) AS status, MAX(content_length) AS content_length
              FROM candidates GROUP BY url)
        GROUP BY status ORDER BY urls DESC
        """
    ).fetchall()
    print(f"\n{'status':<10}{'urls':>7}{'size known':>12}{'total GB':>10}")
    for r in rows:
        gb = (r["bytes"] or 0) / 1e9
        print(f"{r['status']:<10}{r['urls']:>7}{r['sized']:>12}{gb:>10.2f}")

    fetched = conn.execute(
        "SELECT fetch_status, COUNT(DISTINCT url) FROM candidates WHERE fetch_status IS NOT NULL GROUP BY fetch_status"
    ).fetchall()
    if not fetched:
        return
    print("\nfetch: " + ", ".join(f"{s} {n}" for s, n in fetched))
    d = conn.execute(
        """
        SELECT COUNT(*) AS docs, SUM(bytes) AS pdf_bytes, SUM(page_count) AS pages, SUM(text_chars) AS chars,
               SUM(pages_need_ocr) AS ocr_pages, SUM(table_count) AS tables, SUM(toc_entries > 0) AS with_toc
        FROM documents
        """
    ).fetchone()
    ir_bytes = sum(p.stat().st_size for p in (DATA_DIR / "parsed").rglob("*.json.gz"))
    print(
        f"documents: {d['docs']} distinct PDFs, {d['pages']} pages, {d['chars'] / 1e6:.1f}M chars, "
        f"{d['tables']} tables, {d['ocr_pages']} pages need OCR, {d['with_toc']} with an outline"
    )
    print(f"disk: PDFs were {d['pdf_bytes'] / 1e9:.2f} GB, IR kept is {ir_bytes / 1e6:.0f} MB")


if __name__ == "__main__":
    print_status(connect(MANIFEST_PATH))
