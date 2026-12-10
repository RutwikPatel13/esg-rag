"""Query log and researcher feedback (data/app.sqlite), and their export as golden-set candidates.

    python -m esg_rag.feedback stats
    python -m esg_rag.feedback export                          # -> eval/feedback_candidates.jsonl
    python -m esg_rag.feedback export --out /tmp/candidates.jsonl

    from esg_rag.feedback import QueryLog
    log = QueryLog()                       # data/app.sqlite, created on first use
    log.add_feedback(query_id, "passage", 1, chunk_id="ab12...-00042")

The API (esg_rag.api) writes one `queries` row per search or answer, with every
returned passage's sha256 / firm_id / pages, so a rating can be turned into a
golden-set `relevant` entry later without Postgres or the chunk files. Ratings
go in `feedback`, one row per (query, target, chunk): rating the same thing
again overwrites it, so a researcher can change their mind.

`export` writes one candidate per rated query, in the eval/README.md golden
schema plus `"source": "feedback"` and `"status": "needs_review"`:
thumbs-up passages become `relevant` entries (grouped per document, as the
golden set expects), thumbs-down passages go to `not_relevant`, and the answer
rating and comments are kept for the reviewer. Nothing is trusted as-is: a
reviewer confirms each page in the IR before copying an item into
eval/golden_fy2023.jsonl, which this module never writes.

app.sqlite is separate from manifest.sqlite on purpose: it is runtime state
written by the web server, while the manifest belongs to the pipeline stages.

Env: ESG_RAG_APP_DB (default <DATA_DIR>/app.sqlite).
"""

import argparse
import json
import logging
import os
import sqlite3
import statistics
import threading
import uuid
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from esg_rag.config import DATA_DIR, PROJECT_ROOT
from esg_rag.models import Hit

APP_DB_PATH = Path(os.environ.get("ESG_RAG_APP_DB", DATA_DIR / "app.sqlite"))
DEFAULT_OUT = PROJECT_ROOT / "eval" / "feedback_candidates.jsonl"
MAX_COMMENT = 1000

log = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS queries (
    query_id   TEXT PRIMARY KEY,                 -- uuid4, returned to the client
    kind       TEXT NOT NULL CHECK (kind IN ('search', 'answer')),
    query      TEXT NOT NULL,
    filters    TEXT NOT NULL,                    -- JSON, SearchFilters fields as lists
    k          INTEGER,
    rerank     INTEGER,
    passages   TEXT NOT NULL,                    -- JSON list in rank order, see passage_record()
    answer     TEXT,                             -- validated text (the refusal when not grounded)
    raw_answer TEXT,                             -- unvalidated model output, for debugging refusals
    grounded   INTEGER,                          -- NULL for searches and unfinished answers
    citations  TEXT,                             -- JSON list of cited [n]
    error      TEXT,
    models     TEXT NOT NULL,                    -- JSON {llm, embed, rerank}
    timings    TEXT NOT NULL,                    -- JSON, milliseconds
    created_at TEXT NOT NULL                     -- ISO 8601 UTC
);
CREATE INDEX IF NOT EXISTS queries_created_at ON queries (created_at);

CREATE TABLE IF NOT EXISTS feedback (
    feedback_id INTEGER PRIMARY KEY AUTOINCREMENT,
    query_id    TEXT NOT NULL REFERENCES queries (query_id),
    target      TEXT NOT NULL CHECK (target IN ('answer', 'passage')),
    -- '' for answer ratings: UNIQUE treats NULLs as distinct, so a NULL here
    -- would let one answer collect several ratings instead of overwriting.
    chunk_id    TEXT NOT NULL DEFAULT '',
    rating      INTEGER NOT NULL CHECK (rating IN (1, -1)),
    comment     TEXT,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    UNIQUE (query_id, target, chunk_id)
);
"""


class FeedbackError(ValueError):
    """A rating that cannot be stored as asked (unknown query, chunk not in the results)."""

    def __init__(self, message: str, status: int = 422) -> None:
        super().__init__(message)
        self.status = status


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def passage_record(n: int, h: Hit) -> dict[str, Any]:
    """What the log keeps per rank: enough to build a golden `relevant` entry without Postgres."""
    return {
        "n": n,
        "chunk_id": h.chunk_id,
        "sha256": h.sha256,
        "firm_id": h.firm_id,
        "firm_name": h.firm_name,
        "fiscal_year": h.fiscal_year,
        "page_start": h.page_start,
        "page_end": h.page_end,
        "kind": h.kind,
        "url": h.url,
        "score": h.score,
        "lexical_rank": h.lexical_rank,
        "dense_rank": h.dense_rank,
    }


class QueryLog:
    """Thread-safe: every call opens its own short-lived SQLite connection."""

    def __init__(self, path: Path = APP_DB_PATH) -> None:
        self.path = Path(path)
        self._ready = False
        self._init_lock = threading.Lock()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        if not self._ready:
            with self._init_lock:
                if not self._ready:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    with closing(sqlite3.connect(self.path, timeout=10)) as conn:
                        # WAL: the export/stats CLI can read while the server writes.
                        conn.execute("PRAGMA journal_mode=WAL")
                        conn.executescript(SCHEMA)
                    self._ready = True
        # A plain path, not a URI: the repo path contains '#', which a URI would truncate.
        with closing(sqlite3.connect(self.path, timeout=10)) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            with conn:  # commit on success, roll back on error
                yield conn

    # ------------------------------------------------------------ writes from the API

    def log_query(
        self,
        kind: str,
        query: str,
        filters: dict[str, Any],
        hits: list[Hit],
        models: dict[str, str | None],
        timings: dict[str, float],
        k: int | None = None,
        rerank: bool | None = None,
        query_id: str | None = None,
    ) -> str:
        query_id = query_id or str(uuid.uuid4())
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO queries (query_id, kind, query, filters, k, rerank, passages, models, timings, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    query_id,
                    kind,
                    query,
                    json.dumps(filters),
                    k,
                    None if rerank is None else int(rerank),
                    json.dumps([passage_record(n, h) for n, h in enumerate(hits, 1)]),
                    json.dumps(models),
                    json.dumps(_round(timings)),
                    now_iso(),
                ),
            )
        return query_id

    def finish_answer(
        self,
        query_id: str,
        text: str | None,
        raw: str | None,
        grounded: bool | None,
        cited: list[int],
        timings: dict[str, float],
        error: str | None = None,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE queries SET answer = ?, raw_answer = ?, grounded = ?, citations = ?, timings = ?, error = ?"
                " WHERE query_id = ?",
                (
                    text,
                    raw,
                    None if grounded is None else int(grounded),
                    json.dumps(cited),
                    json.dumps(_round(timings)),
                    error,
                    query_id,
                ),
            )

    def add_feedback(self, query_id: str, target: str, rating: int, chunk_id: str | None = None, comment: str | None = None) -> int:
        """Insert or overwrite a rating; returns its feedback_id (stable across overwrites)."""
        if target not in ("answer", "passage"):
            raise FeedbackError("target must be 'answer' or 'passage'")
        if rating not in (1, -1):
            raise FeedbackError("rating must be 1 or -1")
        if comment is not None and len(comment) > MAX_COMMENT:
            raise FeedbackError(f"comment is longer than {MAX_COMMENT} characters")
        with self.connect() as conn:
            row = conn.execute("SELECT kind, passages FROM queries WHERE query_id = ?", (query_id,)).fetchone()
            if row is None:
                raise FeedbackError("unknown query_id", status=404)
            if target == "passage":
                if not chunk_id:
                    raise FeedbackError("chunk_id is required when target is 'passage'")
                # Only passages actually shown can be rated, so the export can
                # always resolve the chunk to a document and pages.
                if chunk_id not in {p["chunk_id"] for p in json.loads(row["passages"])}:
                    raise FeedbackError("chunk_id was not returned for this query_id")
            else:
                if row["kind"] != "answer":
                    raise FeedbackError("this query_id is a search; it has no answer to rate")
                chunk_id = ""
            ts = now_iso()
            cur = conn.execute(
                "INSERT INTO feedback (query_id, target, chunk_id, rating, comment, created_at, updated_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)"
                " ON CONFLICT (query_id, target, chunk_id)"
                " DO UPDATE SET rating = excluded.rating, comment = excluded.comment, updated_at = excluded.updated_at"
                " RETURNING feedback_id",
                (query_id, target, chunk_id, rating, comment or None, ts, ts),
            )
            return int(cur.fetchone()[0])


def _round(timings: dict[str, float]) -> dict[str, float]:
    return {k: round(v, 1) for k, v in timings.items()}


# ---------------------------------------------------------------- export


def _guess_type(filters: dict[str, Any], relevant: list[dict[str, Any]], kinds: set[str]) -> str:
    """Golden `type`, guessed from the rating; the reviewer corrects it (lexical vs semantic needs a human)."""
    if len(relevant) > 1:
        return "multi"
    if filters.get("firm_ids"):
        return "company"
    if kinds == {"table"}:
        return "table"
    return "semantic"


def _pages(p: dict[str, Any]) -> list[int]:
    return list(range(p["page_start"], p["page_end"] + 1))


def build_candidates(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """One golden-schema candidate per query that has at least one rating, oldest first."""
    rows = conn.execute(
        "SELECT q.*, MAX(f.updated_at) AS rated_at FROM queries q JOIN feedback f USING (query_id)"
        " GROUP BY q.query_id ORDER BY q.created_at, q.query_id"
    ).fetchall()
    out: list[dict[str, Any]] = []
    for q in rows:
        passages = {p["chunk_id"]: p for p in json.loads(q["passages"])}
        ratings = conn.execute(
            "SELECT target, chunk_id, rating, comment FROM feedback WHERE query_id = ? ORDER BY feedback_id",
            (q["query_id"],),
        ).fetchall()
        filters = json.loads(q["filters"])

        relevant: dict[str, dict[str, Any]] = {}  # sha256 -> entry; the golden set has one entry per document
        not_relevant: list[dict[str, Any]] = []
        comments: list[dict[str, Any]] = []
        answer_fb: dict[str, Any] | None = None
        up_kinds: set[str] = set()
        for f in ratings:
            if f["comment"]:
                comments.append({"target": f["target"], "chunk_id": f["chunk_id"] or None, "rating": f["rating"], "comment": f["comment"]})
            if f["target"] == "answer":
                answer_fb = {"text": q["answer"], "grounded": None if q["grounded"] is None else bool(q["grounded"]), "rating": f["rating"], "comment": f["comment"]}
                continue
            p = passages[f["chunk_id"]]
            if f["rating"] == 1:
                entry = relevant.setdefault(p["sha256"], {"sha256": p["sha256"], "firm_id": p["firm_id"], "pages": []})
                entry["pages"] = sorted(set(entry["pages"]) | set(_pages(p)))
                up_kinds.add(p["kind"])
            else:
                not_relevant.append(
                    {"sha256": p["sha256"], "firm_id": p["firm_id"], "pages": _pages(p), "chunk_id": p["chunk_id"], "rank": p["n"], "comment": f["comment"]}
                )

        notes = [f"[feedback] from feedback {q['rated_at'][:10]}", "type guessed", "pages are IR pages of the rated chunk; confirm in the IR"]
        if not relevant:
            notes.append("no thumbs-up passage: find the page the researcher needed")
        if answer_fb and answer_fb["rating"] == -1:
            notes.append("answer rated down")
        out.append(
            {
                "id": f"fb-{q['query_id'][:8]}",
                "query": q["query"],
                "type": _guess_type(filters, list(relevant.values()), up_kinds),
                "filters": filters,
                "relevant": list(relevant.values()),
                # Only an answer the researcher endorsed is a usable hint.
                "answer_hint": q["answer"] if answer_fb and answer_fb["rating"] == 1 and q["grounded"] else "",
                "notes": "; ".join(notes),
                "source": "feedback",
                "status": "needs_review",
                "query_id": q["query_id"],
                "kind": q["kind"],
                "answer": answer_fb,
                "not_relevant": not_relevant,
                "comments": comments,
            }
        )
    return out


def export(qlog: QueryLog, out: Path) -> int:
    if out.resolve().parent == (PROJECT_ROOT / "eval").resolve() and out.name.startswith("golden"):
        # The golden files are hand-curated; candidates reach them only through review.
        raise SystemExit(f"refusing to write {out}: export candidates elsewhere and review them first")
    with qlog.connect() as conn:
        candidates = build_candidates(conn)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for c in candidates:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    tmp.replace(out)
    return len(candidates)


# ---------------------------------------------------------------- stats


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[int(q) - 1]


def stats(conn: sqlite3.Connection) -> dict[str, Any]:
    by_kind = dict(conn.execute("SELECT kind, COUNT(*) FROM queries GROUP BY kind").fetchall())
    a = conn.execute(
        "SELECT SUM(grounded = 1), SUM(grounded = 0), SUM(error IS NOT NULL), SUM(grounded IS NULL AND error IS NULL)"
        " FROM queries WHERE kind = 'answer'"
    ).fetchone()
    fb = {
        f"{t}_{'up' if r == 1 else 'down'}": n
        for t, r, n in conn.execute("SELECT target, rating, COUNT(*) FROM feedback GROUP BY target, rating").fetchall()
    }
    latency: dict[str, dict[str, float | None]] = {}
    for kind, key in (("search", "search_ms"), ("answer", "search_ms"), ("answer", "first_token_ms"), ("answer", "total_ms")):
        vals = [
            t[key]
            for (raw,) in conn.execute("SELECT timings FROM queries WHERE kind = ?", (kind,))
            if key in (t := json.loads(raw))
        ]
        latency[f"{kind}.{key}"] = {"n": len(vals), "p50": _pct(vals, 50), "p95": _pct(vals, 95)}
    span = conn.execute("SELECT MIN(created_at), MAX(created_at) FROM queries").fetchone()
    return {
        "queries": by_kind,
        "answers": {"grounded": a[0] or 0, "refused": a[1] or 0, "errors": a[2] or 0, "unfinished": a[3] or 0},
        "feedback": fb,
        "rated_queries": conn.execute("SELECT COUNT(DISTINCT query_id) FROM feedback").fetchone()[0],
        "latency_ms": latency,
        "first": span[0],
        "last": span[1],
    }


def print_stats(s: dict[str, Any]) -> None:
    q = s["queries"]
    print(f"queries     {sum(q.values())} ({q.get('search', 0)} search, {q.get('answer', 0)} answer)  {s['first'] or '-'} .. {s['last'] or '-'}")
    a = s["answers"]
    done = a["grounded"] + a["refused"]
    rate = f"{a['grounded'] / done:.0%}" if done else "-"
    print(f"answers     {a['grounded']} grounded, {a['refused']} refused ({rate} grounded), {a['errors']} errors, {a['unfinished']} unfinished")
    f = s["feedback"]
    print(
        f"feedback    answers +{f.get('answer_up', 0)}/-{f.get('answer_down', 0)}, "
        f"passages +{f.get('passage_up', 0)}/-{f.get('passage_down', 0)}, on {s['rated_queries']} queries"
    )
    for name, v in s["latency_ms"].items():
        if v["n"]:
            print(f"{name:<22} n={v['n']:<4} p50 {v['p50']:>8.0f} ms   p95 {v['p95']:>8.0f} ms")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", type=Path, default=APP_DB_PATH, help="app database (default %(default)s)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("export", help="write golden-set candidates (JSONL) from rated queries")
    ex.add_argument("--out", type=Path, default=DEFAULT_OUT)
    st = sub.add_parser("stats", help="query, grounding, feedback and latency summary")
    st.add_argument("--json", action="store_true")
    args = parser.parse_args()

    if not args.db.exists():
        raise SystemExit(f"{args.db} does not exist yet: run the API (python -m esg_rag.api) and use it first")
    qlog = QueryLog(args.db)
    if args.cmd == "export":
        n = export(qlog, args.out)
        print(f"wrote {n} candidates to {args.out} (status needs_review; never copied into the golden set automatically)")
    else:
        with qlog.connect() as conn:
            s = stats(conn)
        if args.json:
            print(json.dumps(s, indent=2))
        else:
            print_stats(s)


if __name__ == "__main__":
    main()
