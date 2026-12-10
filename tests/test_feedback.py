"""Query log, feedback overwrite, golden-candidate export and stats (SQLite only)."""

import json
from pathlib import Path

import pytest

from esg_rag import feedback
from esg_rag.feedback import FeedbackError, QueryLog, build_candidates, export, stats
from esg_rag.models import Hit

GOLDEN_FIELDS = {"id", "query", "type", "filters", "relevant", "answer_hint", "notes"}


def hit(chunk: str, sha: str, pages: tuple[int, int], kind: str = "text") -> Hit:
    return Hit(
        chunk_id=chunk, sha256=sha, firm_id="008549", firm_name="CONOCOPHILLIPS", fiscal_year=2023,
        section_path=("Methane",), page_start=pages[0], page_end=pages[1], kind=kind, text="t", parent_text="",
        url="https://example.com/r.pdf", score=0.5, lexical_rank=1, dense_rank=2,
    )


HITS = [hit("c1", "s" * 64, (5, 5)), hit("c2", "s" * 64, (7, 8), "table"), hit("c3", "t" * 64, (2, 2))]
MODELS = {"llm": "m", "embed": "e", "rerank": "r"}


@pytest.fixture
def qlog(tmp_path: Path) -> QueryLog:
    return QueryLog(tmp_path / "app.sqlite")


def log_answer(qlog: QueryLog, text: str = "Near-zero methane by 2030 [1].", grounded: bool = True) -> str:
    qid = qlog.log_query("answer", "methane targets?", {"firm_ids": ["008549"]}, HITS, MODELS, {"search_ms": 900.0}, k=6, rerank=True)
    qlog.finish_answer(qid, text, text, grounded, [1] if grounded else [], {"search_ms": 900.0, "first_token_ms": 300.0, "total_ms": 4000.0})
    return qid


def test_rating_the_same_target_overwrites(qlog: QueryLog) -> None:
    qid = log_answer(qlog)
    a = qlog.add_feedback(qid, "passage", 1, chunk_id="c1")
    b = qlog.add_feedback(qid, "passage", -1, chunk_id="c1", comment="2022 data")
    c = qlog.add_feedback(qid, "answer", 1, chunk_id="ignored-for-answers")
    d = qlog.add_feedback(qid, "answer", -1)
    assert a == b and c == d and a != c
    with qlog.connect() as conn:
        assert conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0] == 2


def test_feedback_errors_carry_http_status(qlog: QueryLog) -> None:
    with pytest.raises(FeedbackError) as e:
        qlog.add_feedback("missing", "answer", 1)
    assert e.value.status == 404
    qid = qlog.log_query("search", "q", {}, HITS, MODELS, {})
    for kwargs in ({"target": "answer"}, {"target": "passage"}, {"target": "passage", "chunk_id": "zz"}):
        with pytest.raises(FeedbackError) as e:
            qlog.add_feedback(qid, rating=1, **kwargs)
        assert e.value.status == 422


def test_export_turns_ratings_into_reviewable_golden_candidates(qlog: QueryLog) -> None:
    rated = log_answer(qlog)
    log_answer(qlog)  # never rated: not exported
    qlog.add_feedback(rated, "passage", 1, chunk_id="c1", comment="exactly this")
    qlog.add_feedback(rated, "passage", 1, chunk_id="c2")
    qlog.add_feedback(rated, "passage", -1, chunk_id="c3", comment="other company")
    qlog.add_feedback(rated, "answer", 1)

    with qlog.connect() as conn:
        (cand,) = build_candidates(conn)

    assert GOLDEN_FIELDS <= set(cand)
    assert cand["source"] == "feedback" and cand["status"] == "needs_review"
    assert cand["query"] == "methane targets?" and cand["filters"] == {"firm_ids": ["008549"]}
    # Two thumbs-up chunks of one document become one entry with the union of their pages.
    assert cand["relevant"] == [{"sha256": "s" * 64, "firm_id": "008549", "pages": [5, 7, 8]}]
    assert cand["not_relevant"] == [{"sha256": "t" * 64, "firm_id": "008549", "pages": [2], "chunk_id": "c3", "rank": 3, "comment": "other company"}]
    assert cand["answer_hint"] == "Near-zero methane by 2030 [1]."
    assert cand["type"] == "company"
    assert cand["notes"].startswith("[feedback] from feedback ")
    assert {c["comment"] for c in cand["comments"]} == {"exactly this", "other company"}


def test_thumbs_down_answer_is_listed_with_its_text_and_comment(qlog: QueryLog) -> None:
    qid = log_answer(qlog, text="Wrong claim [1].")
    qlog.add_feedback(qid, "answer", -1, comment="hallucinated the year")

    with qlog.connect() as conn:
        (cand,) = build_candidates(conn)

    assert cand["relevant"] == [] and cand["answer_hint"] == ""
    assert cand["answer"] == {"text": "Wrong claim [1].", "grounded": True, "rating": -1, "comment": "hallucinated the year"}
    assert "answer rated down" in cand["notes"] and "no thumbs-up passage" in cand["notes"]


def test_export_writes_jsonl_but_never_the_golden_file(qlog: QueryLog, tmp_path: Path) -> None:
    qid = log_answer(qlog)
    qlog.add_feedback(qid, "passage", 1, chunk_id="c3")
    out = tmp_path / "cands.jsonl"

    assert export(qlog, out) == 1
    (line,) = out.read_text().splitlines()
    assert json.loads(line)["relevant"][0]["sha256"] == "t" * 64

    golden = feedback.PROJECT_ROOT / "eval" / "golden_fy2023.jsonl"
    before = golden.read_bytes()
    with pytest.raises(SystemExit):
        export(qlog, golden)
    assert golden.read_bytes() == before


def test_stats_counts_and_latency(qlog: QueryLog) -> None:
    qid = log_answer(qlog)
    log_answer(qlog, text="refused", grounded=False)
    qlog.log_query("search", "q", {}, HITS, MODELS, {"search_ms": 120.0})
    qlog.add_feedback(qid, "passage", -1, chunk_id="c2")

    with qlog.connect() as conn:
        s = stats(conn)

    assert s["queries"] == {"answer": 2, "search": 1}
    assert s["answers"] == {"grounded": 1, "refused": 1, "errors": 0, "unfinished": 0}
    assert s["feedback"] == {"passage_down": 1} and s["rated_queries"] == 1
    assert s["latency_ms"]["answer.total_ms"]["p50"] == 4000.0
    assert s["latency_ms"]["search.search_ms"] == {"n": 1, "p50": 120.0, "p95": 120.0}
    feedback.print_stats(s)  # smoke: formatting does not crash on partial data
