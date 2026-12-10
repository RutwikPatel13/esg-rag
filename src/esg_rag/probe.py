"""Check each unchecked candidate URL: is it still a PDF, and how big is it?

    python -m esg_rag.probe

Reads only the first KiB of each file. Re-run to retry rows left as 'retry'.
"""

import asyncio
import sqlite3
from datetime import datetime, timezone
from urllib.parse import urlsplit

import httpx

from esg_rag.config import MANIFEST_PATH
from esg_rag.manifest import connect
from esg_rag.status import print_status

# Many investor-relations CDNs reject non-browser user agents with a 403.
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/129.0 Safari/537.36"
)
MAX_CONCURRENCY = 16
# A few hosts (q4cdn, cloudfront) serve hundreds of these reports; keep it polite.
PER_HOST = 2
ATTEMPTS = 3
HEAD_BYTES = 1024


def classify(http_status: int, head: bytes) -> str:
    if http_status in (200, 206):
        # The PDF spec allows the %PDF marker anywhere in the first KiB.
        return "live" if b"%PDF" in head[:HEAD_BYTES] else "not_pdf"
    if http_status in (404, 410):
        return "dead"
    if http_status in (401, 403):
        return "blocked"
    return "retry"


def total_size(headers: httpx.Headers) -> int | None:
    """Full file size from a ranged response (Content-Range) or a plain one (Content-Length)."""
    content_range = headers.get("content-range", "")
    if "/" in content_range:
        total = content_range.rsplit("/", 1)[1]
        return int(total) if total.isdigit() else None
    length = headers.get("content-length", "")
    return int(length) if length.isdigit() else None


async def probe_url(client: httpx.AsyncClient, url: str) -> dict[str, object]:
    result: dict[str, object] = {}
    for attempt in range(ATTEMPTS):
        try:
            async with client.stream("GET", url, headers={"Range": f"bytes=0-{HEAD_BYTES - 1}"}) as resp:
                head = b""
                async for chunk in resp.aiter_bytes():
                    head += chunk
                    if len(head) >= HEAD_BYTES:
                        break
                status = classify(resp.status_code, head)
                result = {
                    "status": status,
                    "http_status": resp.status_code,
                    "content_type": resp.headers.get("content-type"),
                    # Error pages report sizes too (one claimed 2 GB); only trust a real PDF's.
                    "content_length": total_size(resp.headers) if status == "live" else None,
                    "final_url": str(resp.url),
                    "error": None,
                }
        except httpx.HTTPError as e:
            result = {
                "status": "retry",
                "http_status": None,
                "content_type": None,
                "content_length": None,
                "final_url": None,
                "error": f"{type(e).__name__}: {e}"[:300],
            }
        if result["status"] != "retry":
            break
        await asyncio.sleep(2 * 2**attempt)
    return result


def save(conn: sqlite3.Connection, url: str, result: dict[str, object]) -> None:
    with conn:
        conn.execute(
            """
            UPDATE candidates
            SET status = :status, http_status = :http_status, content_type = :content_type,
                content_length = :content_length, final_url = :final_url, error = :error,
                checked_at = :checked_at
            WHERE url = :url
            """,
            {**result, "url": url, "checked_at": datetime.now(timezone.utc).isoformat()},
        )


async def run(conn: sqlite3.Connection) -> None:
    urls = [r[0] for r in conn.execute("SELECT DISTINCT url FROM candidates WHERE status IN ('new', 'retry')")]
    print(f"Probing {len(urls)} URLs")
    overall = asyncio.Semaphore(MAX_CONCURRENCY)
    per_host: dict[str, asyncio.Semaphore] = {}
    done = 0

    async def worker(client: httpx.AsyncClient, url: str) -> None:
        nonlocal done
        host = urlsplit(url).netloc
        async with per_host.setdefault(host, asyncio.Semaphore(PER_HOST)), overall:
            result = await probe_url(client, url)
        # Single-threaded event loop, so writing from here is safe.
        save(conn, url, result)
        done += 1
        if done % 100 == 0:
            print(f"  {done}/{len(urls)}")

    async with httpx.AsyncClient(
        follow_redirects=True,
        timeout=httpx.Timeout(30.0),
        headers={"User-Agent": USER_AGENT, "Accept": "application/pdf,*/*"},
    ) as client:
        await asyncio.gather(*(worker(client, u) for u in urls))


def main() -> None:
    conn = connect(MANIFEST_PATH)
    asyncio.run(run(conn))
    print_status(conn)


if __name__ == "__main__":
    main()
