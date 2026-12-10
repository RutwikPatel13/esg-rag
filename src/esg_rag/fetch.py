"""Download each live PDF, hash it, parse it to IR, then delete the PDF.

    python -m esg_rag.fetch                 # everything not yet fetched
    python -m esg_rag.fetch --limit 10      # a sample
    python -m esg_rag.fetch --retry-failed  # also retry fetch_failed rows

Resumable: URLs that already have a fetch_status are skipped, and a PDF whose
hash is already in `documents` is not parsed again. Only the IR is kept
(data/parsed/); see CLAUDE.md for why the PDFs are not stored.
"""

import argparse
import asyncio
import hashlib
import shutil
import sqlite3
import uuid
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from esg_rag.config import DATA_DIR, MANIFEST_PATH
from esg_rag.manifest import connect
from esg_rag.parse import PARSER, parse_to_file
from esg_rag.probe import PER_HOST, USER_AGENT
from esg_rag.status import print_status

DOWNLOAD_CONCURRENCY = 6
PARSE_WORKERS = 6
MAX_BYTES = 300_000_000
# Stop starting new downloads below this much free disk.
MIN_FREE_BYTES = 3_000_000_000
TMP_DIR = DATA_DIR / "tmp"


class NotPdf(Exception):
    pass


def ir_relpath(sha256: str) -> Path:
    return Path("parsed") / sha256[:2] / f"{sha256}.json.gz"


def looks_like_pdf(path: Path) -> bool:
    with path.open("rb") as f:
        return b"%PDF" in f.read(1024)


async def download(client: httpx.AsyncClient, url: str, dest: Path) -> tuple[str, int]:
    """Stream url to dest and return (sha256, size)."""
    digest = hashlib.sha256()
    size = 0
    async with client.stream("GET", url) as resp:
        resp.raise_for_status()
        with dest.open("wb") as f:
            async for chunk in resp.aiter_bytes(1 << 16):
                size += len(chunk)
                if size > MAX_BYTES:
                    raise NotPdf(f"larger than {MAX_BYTES} bytes")
                digest.update(chunk)
                f.write(chunk)
    if not looks_like_pdf(dest):
        raise NotPdf("no %PDF marker")
    return digest.hexdigest(), size


def mark(conn: sqlite3.Connection, url: str, status: str, sha256: str | None = None, error: str | None = None) -> None:
    with conn:
        conn.execute(
            "UPDATE candidates SET fetch_status = ?, sha256 = ?, fetch_error = ? WHERE url = ?",
            (status, sha256, error, url),
        )


def already_parsed(conn: sqlite3.Connection, sha256: str) -> bool:
    return conn.execute("SELECT 1 FROM documents WHERE sha256 = ?", (sha256,)).fetchone() is not None


async def run(conn: sqlite3.Connection, limit: int | None, retry_failed: bool) -> None:
    statuses = "fetch_status IS NULL" + (" OR fetch_status = 'fetch_failed'" if retry_failed else "")
    sql = f"SELECT DISTINCT url FROM candidates WHERE status = 'live' AND ({statuses})"
    urls = [r[0] for r in conn.execute(sql + (f" LIMIT {int(limit)}" if limit else ""))]
    print(f"Fetching {len(urls)} PDFs")
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    loop = asyncio.get_running_loop()
    overall = asyncio.Semaphore(DOWNLOAD_CONCURRENCY)
    per_host: dict[str, asyncio.Semaphore] = {}
    counts = {"done": 0, "low_disk": 0}

    async def worker(client: httpx.AsyncClient, pool: ProcessPoolExecutor, url: str) -> None:
        tmp = TMP_DIR / f"{uuid.uuid4().hex}.pdf"
        try:
            async with per_host.setdefault(urlsplit(url).netloc, asyncio.Semaphore(PER_HOST)), overall:
                if shutil.disk_usage(DATA_DIR).free < MIN_FREE_BYTES:
                    counts["low_disk"] += 1
                    return  # left unfetched; re-run once there is space
                sha256, size = await download(client, url, tmp)
            if not already_parsed(conn, sha256):
                rel = ir_relpath(sha256)
                stats = await loop.run_in_executor(pool, parse_to_file, tmp, sha256, DATA_DIR / rel)
                with conn:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO documents
                            (sha256, bytes, page_count, text_chars, pages_need_ocr, table_count, toc_entries,
                             pdf_title, pdf_created, parser, ir_path, parsed_at)
                        VALUES (:sha256, :bytes, :page_count, :text_chars, :pages_need_ocr, :table_count,
                                :toc_entries, :pdf_title, :pdf_created, :parser, :ir_path, :parsed_at)
                        """,
                        {
                            **stats,
                            "sha256": sha256,
                            "bytes": size,
                            "parser": PARSER,
                            "ir_path": str(rel),
                            "parsed_at": datetime.now(timezone.utc).isoformat(),
                        },
                    )
            mark(conn, url, "fetched", sha256=sha256)
        except NotPdf as e:
            mark(conn, url, "not_pdf", error=str(e))
        except httpx.HTTPError as e:
            mark(conn, url, "fetch_failed", error=f"{type(e).__name__}: {e}"[:300])
        except Exception as e:  # a broken PDF must not stop the batch; recorded for inspection
            mark(conn, url, "parse_failed", error=f"{type(e).__name__}: {e}"[:300])
        finally:
            tmp.unlink(missing_ok=True)
            counts["done"] += 1
            if counts["done"] % 25 == 0:
                print(f"  {counts['done']}/{len(urls)}", flush=True)

    async with httpx.AsyncClient(
        follow_redirects=True,
        timeout=httpx.Timeout(60.0),
        headers={"User-Agent": USER_AGENT, "Accept": "application/pdf,*/*"},
    ) as client:
        with ProcessPoolExecutor(PARSE_WORKERS) as pool:
            await asyncio.gather(*(worker(client, pool, u) for u in urls))

    if counts["low_disk"]:
        print(f"Skipped {counts['low_disk']} URLs: less than {MIN_FREE_BYTES / 1e9:.0f} GB free disk")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    conn = connect(MANIFEST_PATH)
    asyncio.run(run(conn, args.limit, args.retry_failed))
    print_status(conn)


if __name__ == "__main__":
    main()
