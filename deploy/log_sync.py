"""Back up the query/feedback log (app.sqlite) to the private HF dataset, because a Space's disk is wiped on restart.

Off unless ESG_RAG_LOG_SYNC=1. entrypoint.sh runs, inside the Space:

    python deploy/log_sync.py restore   # at start: dataset logs/app.sqlite -> ESG_RAG_APP_DB, if there is one
    python deploy/log_sync.py loop      # every ESG_RAG_LOG_SYNC_MINUTES (default 30), and once more on SIGTERM

Each upload is a consistent copy (SQLite backup API, safe while the server
writes) committed as logs/app.sqlite, and only when its content changed, so
an idle Space makes no commits. Git history keeps every version. Anything
logged after the last upload is lost if the Space dies without a SIGTERM.

Env: HF_TOKEN (needs write access to the dataset), ESG_RAG_LOG_REPO (default
ESG_RAG_INDEX_REPO), ESG_RAG_APP_DB (default $ESG_RAG_DATA/app.sqlite).
"""

import hashlib
import logging
import os
import signal
import sqlite3
import sys
import tempfile
import threading
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hf_http import Hub, Upload, token_from  # noqa: E402

REPO = os.environ.get("ESG_RAG_LOG_REPO") or os.environ.get("ESG_RAG_INDEX_REPO", "")
APP_DB = Path(os.environ.get("ESG_RAG_APP_DB") or Path(os.environ.get("ESG_RAG_DATA", "data")) / "app.sqlite")
PATH_IN_REPO = "logs/app.sqlite"
MINUTES = float(os.environ.get("ESG_RAG_LOG_SYNC_MINUTES", "30"))

log = logging.getLogger("log_sync")


def snapshot(db: Path, dest: Path) -> None:
    with closing(sqlite3.connect(db)) as src, closing(sqlite3.connect(dest)) as out:
        src.backup(out)
        # One self-contained file: no -wal sidecar needed to read it back.
        out.execute("PRAGMA journal_mode=DELETE")


def restore(hub: Hub) -> None:
    if APP_DB.exists():
        log.info("%s exists; not restoring", APP_DB)
        return
    if hub.download(REPO, "dataset", PATH_IN_REPO, APP_DB):
        log.info("restored query log from %s", REPO)
    else:
        log.info("no query log in %s yet", REPO)


def sync_once(hub: Hub, last: str | None) -> str | None:
    """Upload if the log changed since `last` (a sha256); returns the current hash."""
    if not APP_DB.exists():
        return last
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "app.sqlite"
        snapshot(APP_DB, copy)
        data = copy.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest == last:
        return last
    url = hub.upload(REPO, "dataset", [Upload(PATH_IN_REPO, data)], "Back up query and feedback log")
    log.info("query log uploaded (%d KB): %s", len(data) // 1024, url)
    return digest


def loop(hub: Hub) -> None:
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    last = None
    while True:
        stopping = stop.wait(MINUTES * 60)
        try:
            last = sync_once(hub, last)
        except Exception as e:  # a failed backup must never take the Space down
            log.warning("query log backup failed: %s", e)
        if stopping:
            return


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if not REPO:
        raise SystemExit("set ESG_RAG_LOG_REPO or ESG_RAG_INDEX_REPO")
    hub = Hub(token_from())
    cmd = sys.argv[1] if len(sys.argv) > 1 else "loop"
    if cmd == "restore":
        restore(hub)
    elif cmd == "once":
        sync_once(hub, None)
    elif cmd == "loop":
        loop(hub)
    else:
        raise SystemExit("usage: log_sync.py restore|once|loop")


if __name__ == "__main__":
    main()
