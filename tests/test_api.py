"""API contract tests (docs/api.md) against a fake backend: no Postgres, no Ollama."""

import asyncio
import json
import sqlite3
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from esg_rag import api
from esg_rag.answer import NO_ANSWER
from esg_rag.feedback import QueryLog
from esg_rag.models import Hit, SearchFilters


def hit(n: int, sha: str = "a" * 64, kind: str = "text") -> Hit:
    return Hit(
        chunk_id=f"{sha[:16]}-{n:05d}", sha256=sha, firm_id="008549", firm_name="CONOCOPHILLIPS", fiscal_year=2023,
        section_path=("Climate", "Methane"), page_start=10 + n, page_end=11 + n, kind=kind,
        text=f"Methane intensity target {n}.", parent_text="", url="https://example.com/cop.pdf",
        score=1.0 / (n + 1), lexical_rank=n + 1, dense_rank=None,
    )


class Fake:
    """Records calls; answers with whatever `reply` says."""

    def __init__(self, hits: list[Hit], reply: list[str] | Exception) -> None:
        self.hits = hits
        self.reply = reply
        self.search_calls: list[tuple[str, SearchFilters | None, int, bool]] = []

    def search(self, query: str, filters: SearchFilters | None, k: int, rerank: bool) -> tuple[list[Hit], dict[str, float]]:
        self.search_calls.append((query, filters, k, rerank))
        return self.hits[:k], {"queue_ms": 0.0, "lexical_ms": 1.0}

    def llm_stream(self, system: str, user: str) -> Iterator[str]:
        assert "[1] CONOCOPHILLIPS" in user
        if isinstance(self.reply, Exception):
            yield "partial "
            raise self.reply
        yield from self.reply


def make_client(tmp_path: Path, fake: Fake, log: QueryLog | None = None, dist: Path | None = None) -> TestClient:
    backend = api.Backend(
        search=fake.search,
        llm_stream=fake.llm_stream,
        health=lambda: {"ok": True, "documents": 2, "chunks": 9, "fiscal_years": [2023], "llm_model": "fake-llm", "embed_model": "fake-embed"},
        facets=lambda: api.facets_from_rows([("008549", "CONOCOPHILLIPS", "SP", 2023)]),
        models={"llm": "fake-llm", "embed": "fake-embed", "rerank": "fake-rerank"},
        log=log or QueryLog(tmp_path / "app.sqlite"),
        dist_dir=dist or tmp_path / "no-dist",
    )
    return TestClient(api.create_app(backend))


def parse_sse(body: str) -> list[tuple[str, dict[str, Any]]]:
    events = []
    for block in body.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def rows(db: Path, sql: str) -> list[sqlite3.Row]:
    with sqlite3.connect(db) as conn:
        conn.row_factory = sqlite3.Row
        return conn.execute(sql).fetchall()


# ---------------------------------------------------------------- health, facets, search


def test_health_and_facets(tmp_path: Path) -> None:
    client = make_client(tmp_path, Fake([], []))
    assert client.get("/api/health").json()["ok"] is True
    assert client.get("/api/facets").json() == {
        "fiscal_years": [2023],
        "indexes": [{"code": "SP", "label": "S&P 500"}],
        "firms": [{"firm_id": "008549", "name": "CONOCOPHILLIPS", "sp_index": "SP", "fiscal_years": [2023]}],
    }


def test_facets_use_latest_name_and_only_present_indexes() -> None:
    out = api.facets_from_rows([("1", "OLD NAME", "MD", 2022), ("1", "NEW NAME", "SP", 2023), ("2", "ACME", "EX", 2023)])
    assert out["fiscal_years"] == [2022, 2023]
    assert [i["code"] for i in out["indexes"]] == ["SP", "EX"]
    assert out["firms"][1] == {"firm_id": "1", "name": "NEW NAME", "sp_index": "SP", "fiscal_years": [2022, 2023]}


def test_search_returns_contract_passages_and_logs_them(tmp_path: Path) -> None:
    fake = Fake([hit(0), hit(1, sha="b" * 64)], [])
    client = make_client(tmp_path, fake)

    resp = client.post("/api/search", json={"query": " SBTi targets ", "filters": {"fiscal_years": [2023], "firm_ids": ["8549"]}, "k": 5, "rerank": False})

    assert resp.status_code == 200
    body = resp.json()
    assert fake.search_calls == [("SBTi targets", SearchFilters(fiscal_years=(2023,), firm_ids=("008549",)), 5, False)]
    p = body["passages"][0]
    assert set(p) == {"n", "chunk_id", "firm_id", "firm_name", "fiscal_year", "section_path", "page_start", "page_end",
                      "kind", "text", "url", "score", "lexical_rank", "dense_rank"}
    assert p["n"] == 1 and p["url"] == "https://example.com/cop.pdf#page=10" and p["section_path"] == ["Climate", "Methane"]
    assert {"search_ms", "lexical_ms"} <= set(body["timings"])

    (row,) = rows(tmp_path / "app.sqlite", "SELECT * FROM queries")
    assert row["query_id"] == body["query_id"] and row["kind"] == "search" and row["rerank"] == 0
    assert json.loads(row["filters"]) == {"fiscal_years": [2023], "firm_ids": ["008549"]}
    logged = json.loads(row["passages"])
    assert [(x["n"], x["sha256"], x["page_start"], x["page_end"]) for x in logged] == [(1, "a" * 64, 10, 11), (2, "b" * 64, 11, 12)]
    assert json.loads(row["models"])["rerank"] is None


@pytest.mark.parametrize(
    "payload",
    [{"query": "x", "k": 31}, {"query": "   "}, {"query": "x", "filters": {"fiscal_year": [2023]}}, {"query": "x", "filters": {"sp_indexes": ["XX"]}}],
)
def test_bad_requests_get_a_string_detail(tmp_path: Path, payload: dict[str, Any]) -> None:
    resp = make_client(tmp_path, Fake([], [])).post("/api/search", json=payload)
    assert resp.status_code == 422
    assert isinstance(resp.json()["detail"], str)


def test_search_failure_is_503_with_detail(tmp_path: Path) -> None:
    fake = Fake([], [])
    client = make_client(tmp_path, fake)

    def broken(*args: Any) -> Any:
        raise RuntimeError("db down")

    client.app.state.backend.search = broken  # routes close over the same Backend object
    resp = client.post("/api/search", json={"query": "x"})
    assert resp.status_code == 503 and "db down" in resp.json()["detail"]


def test_log_failure_never_fails_the_request(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("not a directory")
    client = make_client(tmp_path, Fake([hit(0)], ["Target [1]."]), log=QueryLog(blocker / "app.sqlite"))

    assert client.post("/api/search", json={"query": "x"}).status_code == 200
    events = parse_sse(client.post("/api/answer/stream", json={"question": "x"}).text)
    assert events[-1][0] == "done" and events[-1][1]["grounded"]


# ---------------------------------------------------------------- answers


def test_stream_event_order_and_validated_done(tmp_path: Path) -> None:
    fake = Fake([hit(0), hit(1)], ["ConocoPhillips targets ", "near-zero methane [2]", " and more [7]."])
    client = make_client(tmp_path, fake)

    resp = client.post("/api/answer/stream", json={"question": "Methane targets?", "filters": {"firm_ids": ["008549"]}})

    assert resp.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(resp.text)
    assert [e for e, _ in events] == ["passages", "token", "token", "token", "done"]
    passages, done = events[0][1], events[-1][1]
    assert [p["n"] for p in passages["passages"]] == [1, 2]
    assert "".join(d["text"] for e, d in events if e == "token").endswith("[7].")  # raw, unvalidated
    assert done["grounded"] is True
    assert done["text"] == "ConocoPhillips targets near-zero methane [2] and more."
    assert done["citations"] == [{"n": 2, "firm_name": "CONOCOPHILLIPS", "fiscal_year": 2023, "section": "Climate › Methane",
                                  "page": 11, "url": "https://example.com/cop.pdf#page=11"}]
    assert {"search_ms", "first_token_ms", "llm_ms", "total_ms", "queue_ms"} <= set(done["timings"])
    assert fake.search_calls[0][2:] == (6, True)

    (row,) = rows(tmp_path / "app.sqlite", "SELECT * FROM queries")
    assert row["query_id"] == passages["query_id"] and row["kind"] == "answer"
    assert row["grounded"] == 1 and row["answer"] == done["text"] and row["raw_answer"].endswith("[7].")
    assert json.loads(row["citations"]) == [2]


@pytest.mark.parametrize("reply", [[NO_ANSWER], ["Conoco is great."], ["Fact [9]."]])
def test_refused_or_uncited_answers_are_not_grounded(tmp_path: Path, reply: list[str]) -> None:
    events = parse_sse(make_client(tmp_path, Fake([hit(0)], reply)).post("/api/answer/stream", json={"question": "q"}).text)
    done = events[-1][1]
    assert events[-1][0] == "done"
    assert done["grounded"] is False and done["text"] == NO_ANSWER and done["citations"] == []


def test_no_passages_skips_the_llm(tmp_path: Path) -> None:
    events = parse_sse(make_client(tmp_path, Fake([], RuntimeError("must not be called"))).post("/api/answer/stream", json={"question": "q"}).text)
    assert [e for e, _ in events] == ["passages", "done"]
    assert events[0][1]["passages"] == [] and events[1][1]["grounded"] is False


def test_llm_failure_sends_error_instead_of_done(tmp_path: Path) -> None:
    client = make_client(tmp_path, Fake([hit(0)], RuntimeError("model crashed")))

    events = parse_sse(client.post("/api/answer/stream", json={"question": "q"}).text)

    assert [e for e, _ in events] == ["passages", "token", "error"]
    assert "model crashed" in events[-1][1]["detail"]
    (row,) = rows(tmp_path / "app.sqlite", "SELECT * FROM queries")
    assert "model crashed" in row["error"] and row["grounded"] is None and row["raw_answer"] == "partial "
    assert client.post("/api/answer", json={"question": "q"}).status_code == 503


def test_json_answer_has_done_payload_plus_query_id_and_passages(tmp_path: Path) -> None:
    body = make_client(tmp_path, Fake([hit(0)], ["Target [1]."])).post("/api/answer", json={"question": "q", "k": 3}).json()
    assert set(body) == {"query_id", "passages", "grounded", "text", "citations", "timings"}
    assert body["grounded"] and body["text"] == "Target [1]."


def test_client_disconnect_closes_the_llm_stream_and_is_logged(tmp_path: Path) -> None:
    closed: list[bool] = []

    def llm_stream(system: str, user: str) -> Iterator[str]:
        try:
            yield from ["a ", "b ", "c [1]."]
        finally:
            closed.append(True)  # an open HTTP stream to the LLM would be released here

    fake = Fake([hit(0)], [])
    client = make_client(tmp_path, fake)
    backend = client.app.state.backend
    backend.llm_stream = llm_stream
    response = api.ClosingStreamingResponse(api.sse_body(api.answer_events(backend, api.AnswerIn(question="q"))))
    sent: list[dict[str, Any]] = []

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)
        if len(sent) == 3:  # headers, passages, first token: then the client is gone
            raise OSError("client disconnected")

    async def run() -> list[bool]:
        with pytest.raises(OSError):
            await response.stream_response(send)
        # Checked inside the loop: asyncio.run's shutdown would finalize the
        # generators anyway and hide a missing close.
        return list(closed)

    assert asyncio.run(run()) == [True]
    (row,) = rows(tmp_path / "app.sqlite", "SELECT error, raw_answer FROM queries")
    assert tuple(row) == ("client disconnected", "a ")


def test_disconnect_after_done_keeps_the_logged_answer(tmp_path: Path) -> None:
    client = make_client(tmp_path, Fake([hit(0)], ["Target [1]."]))
    events = api.answer_events(client.app.state.backend, api.AnswerIn(question="q"))
    assert [next(events)[0] for _ in range(3)] == ["passages", "token", "done"]
    events.close()  # the send of "done" failed: the client left just as the answer finished

    (row,) = rows(tmp_path / "app.sqlite", "SELECT grounded, answer, error FROM queries")
    assert tuple(row) == (1, "Target [1].", None)


# ---------------------------------------------------------------- feedback


def test_feedback_roundtrip_and_overwrite(tmp_path: Path) -> None:
    client = make_client(tmp_path, Fake([hit(0), hit(1)], ["Target [1]."]))
    qid = client.post("/api/answer", json={"question": "q"}).json()["query_id"]
    chunk = hit(1).chunk_id

    first = client.post("/api/feedback", json={"query_id": qid, "target": "passage", "chunk_id": chunk, "rating": 1})
    again = client.post("/api/feedback", json={"query_id": qid, "target": "passage", "chunk_id": chunk, "rating": -1, "comment": "wrong year"})
    answer = client.post("/api/feedback", json={"query_id": qid, "target": "answer", "rating": -1})

    assert first.json() == {"ok": True, "feedback_id": again.json()["feedback_id"]}
    assert answer.json()["feedback_id"] != first.json()["feedback_id"]
    fb = rows(tmp_path / "app.sqlite", "SELECT target, chunk_id, rating, comment FROM feedback ORDER BY feedback_id")
    assert [tuple(r) for r in fb] == [("passage", chunk, -1, "wrong year"), ("answer", "", -1, None)]


def test_feedback_rejects_bad_targets(tmp_path: Path) -> None:
    client = make_client(tmp_path, Fake([hit(0)], []))
    qid = client.post("/api/search", json={"query": "q"}).json()["query_id"]

    def post(**kw: Any) -> int:
        return client.post("/api/feedback", json={"query_id": qid, "rating": 1, **kw}).status_code

    assert post(target="passage") == 422  # chunk_id missing
    assert post(target="passage", chunk_id="not-returned") == 422
    assert post(target="answer") == 422  # a search has no answer
    assert post(target="passage", chunk_id=hit(0).chunk_id, comment="x" * 1001) == 422
    assert post(target="passage", chunk_id=hit(0).chunk_id, rating=0) == 422
    assert client.post("/api/feedback", json={"query_id": "nope", "target": "answer", "rating": 1}).status_code == 404
    assert post(target="passage", chunk_id=hit(0).chunk_id) == 200


# ---------------------------------------------------------------- frontend


def test_spa_serves_files_falls_back_to_index_and_never_shadows_api(tmp_path: Path) -> None:
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html>app</html>")
    (dist / "assets" / "app.js").write_text("console.log(1)")
    (tmp_path / "secret.txt").write_text("no")
    client = make_client(tmp_path, Fake([], []), dist=dist)

    assert client.get("/").text == "<html>app</html>"
    assert client.get("/firms/008549").text == "<html>app</html>"
    assert client.get("/assets/app.js").text == "console.log(1)"
    assert client.get("/assets/missing.js").status_code == 404
    assert client.get("/%2e%2e/secret.txt").status_code == 404  # traversal out of dist
    assert client.get("/api/nope").status_code == 404 and client.get("/api/nope").json()["detail"]
    assert client.post("/api/nope").status_code == 404
    assert client.get("/api/health").json()["ok"] is True


def test_missing_frontend_is_a_clear_404(tmp_path: Path) -> None:
    resp = make_client(tmp_path, Fake([], [])).get("/")
    assert resp.status_code == 404 and "frontend not built" in resp.json()["detail"]


# ---------------------------------------------------------------- concurrency


def test_locked_search_runs_one_search_at_a_time(monkeypatch: pytest.MonkeyPatch) -> None:
    from esg_rag import search

    active = 0
    peak = 0
    guard = threading.Lock()

    def slow_search(query: str, filters: SearchFilters | None, k: int, rerank: bool) -> list[Hit]:
        nonlocal active, peak
        with guard:
            active += 1
            peak = max(peak, active)
        search.LAST_TIMINGS.clear()
        search.LAST_TIMINGS["lexical_ms"] = float(len(query))
        time.sleep(0.02)
        with guard:
            active -= 1
        return [hit(len(query))]

    monkeypatch.setattr(search, "search", slow_search)
    results: list[tuple[list[Hit], dict[str, float]]] = []
    threads = [threading.Thread(target=lambda q=q: results.append(api.locked_search(q, None, 5, True))) for q in ("a", "bb", "ccc", "dddd")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert peak == 1
    # Each caller gets its own search's timings, not a neighbour's.
    assert all(t["lexical_ms"] == hits[0].page_start - 10 for hits, t in results)


# ---------------------------------------------------------------- rate limits


class Clock:
    def __init__(self, t: float = 1_000_000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def test_parse_limits() -> None:
    assert api.parse_limits("4/min, 30/day") == [(4, 60), (30, 86400)]
    assert api.parse_limits("") == []
    with pytest.raises(ValueError):
        api.parse_limits("4 per minute")
    assert api.RateLimiter.from_env({}) is None
    assert api.RateLimiter.from_env({"ESG_RAG_RATE_SEARCH_IP": "30/min"}).rules == {"search_ip": [(30, 60)]}


def test_limiter_windows_and_retry_after() -> None:
    clock = Clock(120.0)  # start of a minute window
    lim = api.RateLimiter({"answer_ip": [(2, 60), (3, 86400)]}, clock=clock)
    assert lim.hit("answer_ip", "a") is None and lim.hit("answer_ip", "a") is None
    clock.t = 150.0
    over = lim.hit("answer_ip", "a")
    assert over == api.Limited(2, 60, 30) and over.per == "minute"
    assert lim.hit("answer_ip", "b") is None  # other clients have their own counters
    clock.t = 180.0  # next minute: the per-minute rule resets, the daily one does not
    assert lim.hit("answer_ip", "a") is None
    assert lim.hit("answer_ip", "a").period == 86400  # 3 per day reached
    assert lim.hit("search_ip", "a") is None  # scope without rules is unlimited


def test_search_is_limited_per_forwarded_ip(tmp_path: Path) -> None:
    client = make_client(tmp_path, Fake([hit(0)], []))
    client.app.state.backend.limits = api.RateLimiter({"search_ip": [(2, 60)]})

    def post(ip: str) -> Any:
        return client.post("/api/search", json={"query": "x"}, headers={"X-Forwarded-For": f"{ip}, 10.0.0.1"})

    assert [post("1.1.1.1").status_code for _ in range(2)] == [200, 200]
    resp = post("1.1.1.1")
    assert resp.status_code == 429 and isinstance(resp.json()["detail"], str)
    assert "limit 2 per minute" in resp.json()["detail"] and int(resp.headers["retry-after"]) >= 1
    assert post("2.2.2.2").status_code == 200  # the first X-Forwarded-For entry is the client


def test_global_answer_cap_covers_both_answer_routes(tmp_path: Path) -> None:
    fake = Fake([hit(0)], ["Target [1]."])
    client = make_client(tmp_path, fake)
    client.app.state.backend.limits = api.RateLimiter({"answer_ip": [(10, 60)], "answer_global": [(2, 86400)]})

    assert client.post("/api/answer", json={"question": "q"}, headers={"X-Forwarded-For": "1.1.1.1"}).status_code == 200
    events = parse_sse(client.post("/api/answer/stream", json={"question": "q"}, headers={"X-Forwarded-For": "2.2.2.2"}).text)
    assert events[-1][0] == "done"
    resp = client.post("/api/answer/stream", json={"question": "q"}, headers={"X-Forwarded-For": "3.3.3.3"})
    assert resp.status_code == 429 and resp.headers["content-type"].startswith("application/json")
    assert "shared answer budget" in resp.json()["detail"]
    assert len(fake.search_calls) == 2  # a refused request never reaches retrieval
    assert client.post("/api/search", json={"query": "x"}).status_code == 200  # search is not capped by it
