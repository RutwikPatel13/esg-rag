"""HTTP API for search, streamed cited answers and feedback (contract: docs/api.md).

    python -m esg_rag.api                          # http://127.0.0.1:8000
    python -m esg_rag.api --host 0.0.0.0 --port 8080 --no-warm
    uvicorn esg_rag.api:app                        # same app, default backend

    curl -s localhost:8000/api/health
    curl -s localhost:8000/api/search -H 'content-type: application/json' -d '{"query": "SBTi validated targets"}'
    curl -sN localhost:8000/api/answer/stream -H 'content-type: application/json' \\
         -d '{"question": "What methane targets has ConocoPhillips set?"}'

Endpoints are plain `def`, so FastAPI runs each in its threadpool. The
expensive, shared state is in esg_rag.search: one module-level psycopg
connection, cached embedder and reranker, and a module-level LAST_TIMINGS
dict. A psycopg connection must not run two queries at once from two
threads, and LAST_TIMINGS would mix two requests' numbers, so every search
call goes through one process-wide lock (locked_search). That serialises
retrieval (~0.5-4 s) but not generation: the LLM stream, which is most of an
answer's time, runs outside the lock, and Ollama queues concurrent
generations itself. A connection per request would need search.py to take a
connection argument, and would still contend for the same CPU-bound
reranker; for a single-researcher local tool the lock is the simpler, safe
choice. Wait time for the lock is reported as timings.queue_ms.

Every search and answer is logged to data/app.sqlite (esg_rag.feedback).
Logging is best effort: a failed write is logged and the request carries on.

The built frontend (web/dist) is served at / with an SPA fallback to
index.html. It is looked up per request, so building the UI needs no restart.

Rate limits (off unless set; the Docker image sets them): fixed windows of
"N/unit" rules, comma-separated, unit one of s, min, hour, day; day windows
reset at 00:00 UTC. Counters live in memory, so a restart resets them.
  ESG_RAG_RATE_ANSWER_IP      per client IP, both answer routes (e.g. "4/min,30/day")
  ESG_RAG_RATE_SEARCH_IP      per client IP, /api/search
  ESG_RAG_RATE_ANSWER_GLOBAL  all clients together, answer routes: keeps the
                              hosted LLMs inside their free quotas
The client IP is the first X-Forwarded-For entry (the Space sits behind a
proxy), else the socket peer. A client can forge that header to dodge its
per-IP limit, but not the global cap, which is what bounds LLM spend.

Env: see esg_rag.answer (LLM), esg_rag.search (retrieval), esg_rag.feedback (ESG_RAG_APP_DB).
"""

import argparse
import json
import logging
import math
import os
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool
from starlette.types import Send

from esg_rag import answer as answer_mod
from esg_rag.answer import Answer, Done, Passages, Token, answer_stream
from esg_rag.config import PROJECT_ROOT
from esg_rag.feedback import MAX_COMMENT, FeedbackError, QueryLog
from esg_rag.models import Hit, SearchFilters

DIST_DIR = PROJECT_ROOT / "web" / "dist"
INDEX_LABELS = {"SP": "S&P 500", "MD": "S&P MidCap 400", "SM": "S&P SmallCap 600", "EX": "Outside the S&P 1500"}
MAX_QUERY_CHARS = 1000

logger = logging.getLogger("esg_rag.api")

# (query, filters, k, rerank) -> (hits, timing breakdown in ms)
SearchFn = Callable[[str, SearchFilters | None, int, bool], tuple[list[Hit], dict[str, float]]]


# ---------------------------------------------------------------- request bodies


class FiltersIn(BaseModel):
    # forbid: a typo like "fiscal_year" would otherwise silently mean "no filter"
    model_config = ConfigDict(extra="forbid")

    fiscal_years: list[int] | None = None
    firm_ids: list[str] | None = None
    sp_indexes: list[Literal["SP", "MD", "SM", "EX"]] | None = None

    def to_search(self) -> SearchFilters:
        return SearchFilters(
            fiscal_years=tuple(self.fiscal_years) if self.fiscal_years else None,
            # GVKEYs are stored zero-padded; accept "7620" for "007620" as the CLI does.
            firm_ids=tuple(f.strip().zfill(6) for f in self.firm_ids) if self.firm_ids else None,
            sp_indexes=tuple(self.sp_indexes) if self.sp_indexes else None,
        )


class SearchIn(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    filters: FiltersIn | None = None
    k: int = Field(10, ge=1, le=30)
    rerank: bool = True


class AnswerIn(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    filters: FiltersIn | None = None
    k: int = Field(6, ge=1, le=30)


class FeedbackIn(BaseModel):
    query_id: str = Field(min_length=1)
    target: Literal["answer", "passage"]
    chunk_id: str | None = None
    rating: Literal[1, -1]
    comment: str | None = Field(None, max_length=MAX_COMMENT)


def filters_of(body: SearchIn | AnswerIn) -> SearchFilters | None:
    return body.filters.to_search() if body.filters else None


def filters_json(f: SearchFilters | None) -> dict[str, list[Any]]:
    """Golden-set style: SearchFilters fields as lists, empty ones left out."""
    if f is None:
        return {}
    return {k: list(v) for k, v in asdict(f).items() if v}


# ---------------------------------------------------------------- response shapes


def passage_json(n: int, h: Hit) -> dict[str, Any]:
    return {
        "n": n,
        "chunk_id": h.chunk_id,
        "firm_id": h.firm_id,
        "firm_name": h.firm_name,
        "fiscal_year": h.fiscal_year,
        "section_path": list(h.section_path),
        "page_start": h.page_start,
        "page_end": h.page_end,
        "kind": h.kind,
        "text": h.text,
        "url": f"{h.url}#page={h.page_start}",
        "score": float(h.score),
        "lexical_rank": h.lexical_rank,
        "dense_rank": h.dense_rank,
    }


def done_json(a: Answer, timings: dict[str, float]) -> dict[str, Any]:
    return {
        "grounded": a.grounded,
        "text": a.text,
        "citations": [asdict(c) for c in a.citations],
        "timings": rounded(timings),
    }


def rounded(timings: dict[str, float]) -> dict[str, float]:
    return {k: round(v, 1) for k, v in timings.items()}


def describe(e: Exception) -> str:
    """A short, user-facing reason; the traceback goes to the server log."""
    if isinstance(e, httpx.ConnectError):
        return f"cannot reach {e.request.url.host}:{e.request.url.port} ({e.request.url.path}); is Ollama running?"
    if isinstance(e, httpx.HTTPStatusError):
        return f"LLM endpoint returned HTTP {e.response.status_code}: {e.response.text[:200]}"
    if isinstance(e, httpx.TimeoutException):
        return "LLM endpoint timed out"
    if isinstance(e, answer_mod.LLMUnavailable):
        return str(e)
    if type(e).__module__.startswith("psycopg"):
        return f"search index unavailable ({type(e).__name__}); is Postgres running?"
    return f"{type(e).__name__}: {e}"[:300]


def sse(event: str, data: dict[str, Any]) -> str:
    # json.dumps escapes newlines, so each payload is exactly one data: line.
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


# ---------------------------------------------------------------- backend (real or fake)


@dataclass
class Backend:
    """Everything the routes touch outside the process; tests pass fakes."""

    search: SearchFn
    llm_stream: Callable[[str, str], Iterator[str]]
    health: Callable[[], dict[str, Any]]
    facets: Callable[[], dict[str, Any]]
    models: dict[str, str]
    log: QueryLog
    dist_dir: Path = DIST_DIR
    warm: Callable[[], None] | None = None
    limits: "RateLimiter | None" = None


# ---------------------------------------------------------------- rate limits


PERIODS = {"s": 1, "sec": 1, "min": 60, "minute": 60, "h": 3600, "hour": 3600, "day": 86400}
PERIOD_NAMES = {1: "second", 60: "minute", 3600: "hour", 86400: "day"}


def parse_limits(spec: str) -> list[tuple[int, int]]:
    """'4/min,30/day' -> [(4, 60), (30, 86400)]; '' -> no limit."""
    rules = []
    for part in spec.split(","):
        if not part.strip():
            continue
        count, _, unit = part.strip().partition("/")
        if unit.strip() not in PERIODS or not count.strip().isdigit():
            raise ValueError(f"bad rate limit {part.strip()!r}: expected N/unit with unit in {', '.join(PERIODS)}")
        rules.append((int(count), PERIODS[unit.strip()]))
    return rules


@dataclass(frozen=True)
class Limited:
    limit: int
    period: int
    retry_after: int  # seconds until this window ends

    @property
    def per(self) -> str:
        return PERIOD_NAMES.get(self.period, f"{self.period} s")


class RateLimiter:
    """Fixed-window request counters per (scope, key), in memory and thread-safe.

    Windows are aligned to the Unix epoch, so day windows reset at 00:00 UTC.
    Fixed windows allow a burst of up to 2x a limit across a boundary, which
    is fine for keeping a free demo inside its quotas.
    """

    def __init__(self, rules: dict[str, list[tuple[int, int]]], clock: Callable[[], float] = time.time) -> None:
        self.rules = {scope: r for scope, r in rules.items() if r}
        self.clock = clock
        self._counts: dict[tuple[str, str, int, int], int] = {}
        self._lock = threading.Lock()

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "RateLimiter | None":
        env = dict(os.environ) if env is None else env
        limiter = cls({
            "answer_ip": parse_limits(env.get("ESG_RAG_RATE_ANSWER_IP", "")),
            "search_ip": parse_limits(env.get("ESG_RAG_RATE_SEARCH_IP", "")),
            "answer_global": parse_limits(env.get("ESG_RAG_RATE_ANSWER_GLOBAL", "")),
        })
        return limiter if limiter.rules else None

    def hit(self, scope: str, key: str) -> Limited | None:
        """Count one request against every rule of `scope`, or, if any rule is
        already full, count nothing and return that rule."""
        rules = self.rules.get(scope)
        if not rules:
            return None
        now = self.clock()
        with self._lock:
            slots = []
            for limit, period in rules:
                window = int(now // period)
                slot = (scope, key, period, window)
                if self._counts.get(slot, 0) >= limit:
                    return Limited(limit, period, max(1, math.ceil((window + 1) * period - now)))
                slots.append(slot)
            for slot in slots:
                self._counts[slot] = self._counts.get(slot, 0) + 1
            if len(self._counts) > 10_000:
                # Drop finished windows; only needed once many IPs have been seen.
                self._counts = {k: v for k, v in self._counts.items() if (k[3] + 1) * k[2] > now}
        return None


def client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "")
    first = forwarded.split(",")[0].strip()
    if first:
        return first
    return request.client.host if request.client else "unknown"


def enforce_limits(backend: Backend, request: Request, kind: Literal["answer", "search"]) -> None:
    """Raise 429 (string detail, Retry-After header) when a limit is reached."""
    if backend.limits is None:
        return
    over = backend.limits.hit(f"{kind}_ip", client_ip(request))
    if over is not None:
        raise HTTPException(
            429,
            f"Too many {kind} requests from your address (limit {over.limit} per {over.per}). Try again in {over.retry_after} s.",
            headers={"Retry-After": str(over.retry_after)},
        )
    if kind == "answer":
        # Checked after the per-IP rule, so a client already over its own
        # limit cannot use up everyone's shared budget.
        over = backend.limits.hit("answer_global", "*")
        if over is not None:
            raise HTTPException(
                429,
                f"This demo's shared answer budget is used up (limit {over.limit} per {over.per}); "
                f"it resets in {over.retry_after} s. Search still works.",
                headers={"Retry-After": str(over.retry_after)},
            )


_SEARCH_LOCK = threading.Lock()


def locked_search(query: str, filters: SearchFilters | None, k: int, rerank: bool) -> tuple[list[Hit], dict[str, float]]:
    """esg_rag.search.search, one call at a time (see module docstring)."""
    from esg_rag import search  # deferred: pulls in index/pgvector, not needed by tests

    t = time.perf_counter()
    with _SEARCH_LOCK:
        queue_ms = (time.perf_counter() - t) * 1000
        hits = search.search(query, filters, k=k, rerank=rerank)
        breakdown = dict(search.LAST_TIMINGS)  # copied under the lock, before the next search clears it
    return hits, {"queue_ms": queue_ms, **breakdown}


def warm_search() -> None:
    """Open the DB connection and load embedder + reranker, so the first query is not a cold start."""
    from esg_rag import search
    from esg_rag.index import EMBED_MODEL, get_embedder

    with _SEARCH_LOCK:
        search.get_conn()
        next(iter(get_embedder(EMBED_MODEL).query_embed("warm up")))
        search.get_reranker(search.RERANK_MODEL)


def pg_health() -> tuple[dict[str, Any], list[str]]:
    from esg_rag import db

    try:
        # Own short-lived connection: health must not wait behind a search holding the lock.
        with db.connect(autocommit=True) as conn:
            docs, chunks, years = conn.execute(
                "SELECT count(DISTINCT sha256), count(DISTINCT chunk_id),"
                " coalesce(array_agg(DISTINCT fiscal_year ORDER BY fiscal_year), '{}') FROM chunks"
            ).fetchone()
        return {"documents": docs, "chunks": chunks, "fiscal_years": list(years)}, []
    except Exception as e:
        return {"documents": None, "chunks": None, "fiscal_years": []}, [f"Postgres: {describe(e)}"]


def model_health(llm_model: str, embed_model: str) -> list[str]:
    from esg_rag.index import EMBED_BACKEND, OLLAMA_URL

    problems = []
    # Only the local model is probed: hosted providers are not pinged per
    # health check (it would spend their rate limits), and they fail over.
    for p in (p for p in answer_mod.PROVIDERS if p.name == "local"):
        headers = {"Authorization": f"Bearer {p.key}"} if p.key else {}
        try:
            resp = httpx.get(f"{p.url}/models", headers=headers, timeout=3)
            resp.raise_for_status()
            if p.model not in {m["id"] for m in resp.json().get("data", [])}:
                problems.append(f"LLM model {p.model} is not served at {p.url}")
        except Exception as e:
            problems.append(f"LLM endpoint {p.url}: {describe(e)}")
    if embed_model.startswith("ollama/") and EMBED_BACKEND != "fastembed":
        name = embed_model.removeprefix("ollama/")
        try:
            resp = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=3)
            resp.raise_for_status()
            if name not in {m["name"] for m in resp.json().get("models", [])}:
                problems.append(f"embedding model {name} is not pulled in Ollama")
        except Exception as e:
            problems.append(f"Ollama {OLLAMA_URL}: {describe(e)}")
    return problems


def real_facets() -> dict[str, Any]:
    from esg_rag import db

    with db.connect(autocommit=True) as conn:
        rows = conn.execute(
            "SELECT f.firm_id, f.name, f.sp_index, f.fiscal_year"
            " FROM (SELECT DISTINCT firm_id, fiscal_year FROM chunks) c JOIN firms f USING (firm_id, fiscal_year)"
            " ORDER BY f.firm_id, f.fiscal_year"
        ).fetchall()
    return facets_from_rows(rows)


def facets_from_rows(rows: list[tuple[str, str, str, int]]) -> dict[str, Any]:
    """(firm_id, name, sp_index, fiscal_year) rows, sorted by year -> the /api/facets body."""
    firms: dict[str, dict[str, Any]] = {}
    for firm_id, name, sp_index, year in rows:
        f = firms.setdefault(firm_id, {"firm_id": firm_id, "fiscal_years": []})
        # Names and index membership change over time; show the latest year's.
        f["name"], f["sp_index"] = name, sp_index
        f["fiscal_years"].append(year)
    codes = {f["sp_index"] for f in firms.values()}
    return {
        "fiscal_years": sorted({r[3] for r in rows}),
        "indexes": [{"code": c, "label": label} for c, label in INDEX_LABELS.items() if c in codes],
        "firms": sorted(
            ({"firm_id": f["firm_id"], "name": f["name"], "sp_index": f["sp_index"], "fiscal_years": f["fiscal_years"]} for f in firms.values()),
            key=lambda f: f["name"],
        ),
    }


def default_backend() -> Backend:
    from esg_rag.index import EMBED_MODEL
    from esg_rag.search import RERANK_MODEL

    models = {"llm": answer_mod.LLM_LABEL, "embed": EMBED_MODEL, "rerank": RERANK_MODEL}

    def health() -> dict[str, Any]:
        stats, problems = pg_health()
        problems += model_health(models["llm"], models["embed"])
        body = {"ok": not problems, **stats, "llm_model": models["llm"], "embed_model": models["embed"]}
        return body | ({"problems": problems} if problems else {})

    return Backend(
        search=locked_search,
        llm_stream=answer_mod.chat_stream,
        health=health,
        facets=real_facets,
        models=models,
        log=QueryLog(),
        warm=warm_search,
        limits=RateLimiter.from_env(),
    )


# ---------------------------------------------------------------- answer events


def answer_events(backend: Backend, body: AnswerIn) -> Iterator[tuple[str, dict[str, Any]]]:
    """(event, payload) pairs in contract order; shared by the SSE and the JSON answer routes.

    Never raises for backend failures: they become a final ("error", {...}).
    """
    query_id = str(uuid.uuid4())
    filters = filters_of(body)
    breakdown: dict[str, float] = {}
    raw: list[str] = []
    logged = False
    finished = False  # done/error already logged; a late disconnect must not overwrite it
    t0 = time.perf_counter()

    def search_fn(q: str, f: SearchFilters | None, k: int) -> list[Hit]:
        hits, parts = backend.search(q, f, k, True)
        breakdown.update(parts)
        return hits

    def log_start(hits: list[Hit], timings: dict[str, float]) -> None:
        nonlocal logged
        logged = True
        best_effort(
            backend.log.log_query, "answer", body.question, filters_json(filters), hits, backend.models,
            timings, k=body.k, rerank=True, query_id=query_id,
        )

    stream = answer_stream(body.question, filters, k=body.k, search_fn=search_fn, stream_fn=backend.llm_stream)
    try:
        for ev in stream:
            if isinstance(ev, Passages):
                # Logged before the first token so passages can be rated while the answer streams.
                log_start(ev.hits, {"search_ms": ev.search_ms, **breakdown})
                yield "passages", {"query_id": query_id, "passages": [passage_json(n, h) for n, h in enumerate(ev.hits, 1)]}
            elif isinstance(ev, Token):
                raw.append(ev.text)
                yield "token", {"text": ev.text}
            elif isinstance(ev, Done):
                a = ev.answer
                timings = {**a.timings, **breakdown}
                best_effort(backend.log.finish_answer, query_id, a.text, "".join(raw), a.grounded, [c.n for c in a.citations], timings)
                finished = True
                yield "done", done_json(a, timings)
    except GeneratorExit:
        # The client went away mid-stream. Closing the inner generator closes
        # the HTTP stream to the LLM, which stops generation.
        stream.close()
        if not finished:
            best_effort(backend.log.finish_answer, query_id, None, "".join(raw), None, [], {"total_ms": (time.perf_counter() - t0) * 1000}, error="client disconnected")
        raise
    except Exception as e:
        logger.exception("answer failed: %r", body.question)
        detail = describe(e)
        if not logged:
            log_start([], {})
        timings = {"total_ms": (time.perf_counter() - t0) * 1000, **breakdown}
        best_effort(backend.log.finish_answer, query_id, None, "".join(raw) or None, None, [], timings, error=detail)
        finished = True
        yield "error", {"detail": detail}


def best_effort(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
    """Run a log write; a failure is reported in the server log and never reaches the user."""
    try:
        fn(*args, **kwargs)
    except Exception:
        logger.exception("query log write failed (%s); request continues", getattr(fn, "__name__", fn))


# ---------------------------------------------------------------- streaming


class ClosingStreamingResponse(StreamingResponse):
    """A StreamingResponse that closes its body iterator however the stream ends.

    Under uvicorn (ASGI 2.4) Starlette learns of a disconnect only when a send
    fails, then abandons the iterator without closing it. An abandoned answer
    would keep its HTTP stream to the LLM open (so the model keeps generating)
    and leave its log row unfinished until garbage collection.
    """

    async def stream_response(self, send: Send) -> None:
        try:
            await super().stream_response(send)
        finally:
            aclose = getattr(self.body_iterator, "aclose", None)
            if aclose is not None:
                await aclose()


async def sse_body(events: Iterator[tuple[str, dict[str, Any]]]) -> AsyncIterator[str]:
    """SSE frames from a blocking event iterator, each step run in the threadpool."""
    try:
        while True:
            # next() with a default: StopIteration cannot cross a thread boundary.
            item = await run_in_threadpool(next, events, None)
            if item is None:
                return
            yield sse(*item)
    finally:
        close = getattr(events, "close", None)
        if close is not None:
            await run_in_threadpool(close)


# ---------------------------------------------------------------- app


def create_app(backend: Backend | None = None) -> FastAPI:
    backend = backend or default_backend()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if backend.warm is not None:
            # Background thread: the server accepts requests at once; the first
            # search simply waits on the lock until warm-up is done.
            def warm() -> None:
                t = time.perf_counter()
                try:
                    backend.warm()
                    logger.info("search warm in %.1f s", time.perf_counter() - t)
                except Exception as e:
                    logger.warning("warm-up failed (%s); first request will retry", describe(e))

            threading.Thread(target=warm, name="warm", daemon=True).start()
        yield

    app = FastAPI(title="esg-rag", version="0.1.0", lifespan=lifespan)
    app.state.backend = backend

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        # Contract: detail is one string, not FastAPI's default list of error objects.
        msgs = [f"{'.'.join(str(p) for p in e['loc'] if p != 'body')}: {e['msg']}" for e in exc.errors()]
        return JSONResponse({"detail": "; ".join(msgs) or "invalid request"}, status_code=422)

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return backend.health()

    @app.get("/api/facets")
    def facets() -> dict[str, Any]:
        try:
            return backend.facets()
        except Exception as e:
            logger.exception("facets failed")
            raise HTTPException(503, describe(e)) from e

    @app.post("/api/search")
    def search(body: SearchIn, request: Request) -> dict[str, Any]:
        enforce_limits(backend, request, "search")
        filters = filters_of(body)
        t = time.perf_counter()
        try:
            hits, breakdown = backend.search(body.query, filters, body.k, body.rerank)
        except Exception as e:
            logger.exception("search failed: %r", body.query)
            raise HTTPException(503, describe(e)) from e
        timings = {"search_ms": (time.perf_counter() - t) * 1000, **breakdown}
        query_id = str(uuid.uuid4())
        models = {**backend.models, "rerank": backend.models.get("rerank") if body.rerank else None}
        best_effort(
            backend.log.log_query, "search", body.query, filters_json(filters), hits, models, timings,
            k=body.k, rerank=body.rerank, query_id=query_id,
        )
        return {"query_id": query_id, "passages": [passage_json(n, h) for n, h in enumerate(hits, 1)], "timings": rounded(timings)}

    @app.post("/api/answer/stream")
    def answer_stream_route(body: AnswerIn, request: Request) -> StreamingResponse:
        enforce_limits(backend, request, "answer")  # before streaming starts, so it is a real 429
        return ClosingStreamingResponse(
            sse_body(answer_events(backend, body)),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/answer")
    def answer_route(body: AnswerIn, request: Request) -> dict[str, Any]:
        enforce_limits(backend, request, "answer")
        out: dict[str, Any] = {}
        for event, data in answer_events(backend, body):
            if event == "passages":
                out.update(data)
            elif event == "done":
                out.update(data)
            elif event == "error":
                raise HTTPException(503, data["detail"])
        return out

    @app.post("/api/feedback")
    def feedback(body: FeedbackIn) -> dict[str, Any]:
        try:
            feedback_id = backend.log.add_feedback(body.query_id, body.target, body.rating, body.chunk_id, body.comment)
        except FeedbackError as e:
            raise HTTPException(e.status, str(e)) from e
        except Exception as e:
            # Unlike query logging, storing the rating is this request's whole job.
            logger.exception("feedback write failed")
            raise HTTPException(503, f"could not store feedback: {describe(e)}") from e
        return {"ok": True, "feedback_id": feedback_id}

    @app.api_route("/api/{rest:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"], include_in_schema=False)
    def api_not_found(rest: str) -> None:
        # Keeps unknown /api paths from falling through to the SPA's index.html.
        raise HTTPException(404, f"no such endpoint: /api/{rest}")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str) -> FileResponse:
        dist = backend.dist_dir.resolve()
        index = dist / "index.html"
        if not index.is_file():
            raise HTTPException(404, f"frontend not built ({dist} has no index.html); use the Vite dev server or build web/")
        if path:
            f = (dist / path).resolve()
            if f.is_file() and f.is_relative_to(dist):
                return FileResponse(f)
            if "." in Path(path).name:
                # A missing asset must 404, not come back as HTML with a 200.
                raise HTTPException(404, f"not found: /{path}")
        # index.html names hashed bundles, so it must never be served stale.
        return FileResponse(index, headers={"Cache-Control": "no-cache"})

    return app


app = create_app()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-warm", action="store_true", help="skip loading search models at startup")
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args()

    import uvicorn

    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # httpx logs every embed and chat request at INFO; uvicorn's access log already covers requests.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    backend = default_backend()
    if args.no_warm:
        backend.warm = None
    uvicorn.run(create_app(backend), host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
