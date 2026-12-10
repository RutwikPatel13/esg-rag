import json
import math
from collections import Counter
from pathlib import Path

import pytest

from esg_rag.evaluate import (
    GOLDEN_PATH,
    TYPES,
    Relevant,
    build_report,
    evaluate_item,
    filters_from_dict,
    format_table,
    load_golden,
    matches,
    mrr_at_k,
    ndcg_at_k,
    parse_item,
    percentile,
    recall_at_k,
    run_eval,
    write_report,
)
from esg_rag.models import Hit, SearchFilters

A = "a" * 64
B = "b" * 64
C = "c" * 64


def hit(sha: str, start: int, end: int | None = None, firm: str = "000001") -> Hit:
    return Hit(
        chunk_id=f"{sha[:16]}-00000", sha256=sha, firm_id=firm, firm_name="Acme Corp", fiscal_year=2023,
        section_path=(), page_start=start, page_end=end if end is not None else start, kind="text",
        text="Scope 1 fell 12%.", parent_text="", url="https://x/r.pdf", score=1.0,
        lexical_rank=None, dense_rank=None,
    )


def item_row(**over: object) -> dict:
    row = {
        "id": "t-1", "query": "q", "type": "lexical", "filters": {},
        "relevant": [{"sha256": A, "firm_id": "000001", "pages": [5]}],
        "answer_hint": "", "notes": "",
    }
    return row | over


# ---------------------------------------------------------------- matching


def test_match_requires_same_doc_and_page_overlap() -> None:
    rel = Relevant(A, "000001", (5, 9))
    assert matches(hit(A, 5), rel)
    assert matches(hit(A, 3, 5), rel)  # chunk spanning into the labelled page counts
    assert matches(hit(A, 8, 12), rel)
    assert not matches(hit(A, 6, 8), rel)  # between labelled pages, touches neither
    assert not matches(hit(B, 5), rel)


# ---------------------------------------------------------------- metrics


def test_recall_counts_each_relevant_entry_once() -> None:
    rels = [Relevant(A, "1", (1,)), Relevant(B, "2", (1,))]
    hits = [hit(A, 1), hit(A, 1), hit(C, 1), hit(B, 1)]
    assert recall_at_k(hits, rels, 2) == 0.5
    assert recall_at_k(hits, rels, 4) == 1.0
    assert recall_at_k([], rels, 10) == 0.0


def test_mrr_uses_first_relevant_rank_within_cutoff() -> None:
    rels = [Relevant(A, "1", (3,))]
    assert mrr_at_k([hit(B, 1), hit(A, 3)], rels) == 0.5
    assert mrr_at_k([hit(B, 1)] * 10 + [hit(A, 3)], rels, 10) == 0.0


def test_ndcg_perfect_and_partial() -> None:
    rels = [Relevant(A, "1", (1,)), Relevant(B, "2", (1,))]
    assert ndcg_at_k([hit(A, 1), hit(B, 1)], rels) == pytest.approx(1.0)
    # Only B found, at rank 2: DCG = 1/log2(3); ideal = 1 + 1/log2(3).
    expected = (1 / math.log2(3)) / (1 + 1 / math.log2(3))
    assert ndcg_at_k([hit(C, 1), hit(B, 1)], rels) == pytest.approx(expected)


def test_ndcg_does_not_reward_repeating_one_document() -> None:
    rels = [Relevant(A, "1", (1,)), Relevant(B, "2", (1,))]
    repeated = ndcg_at_k([hit(A, 1), hit(A, 1)], rels)
    diverse = ndcg_at_k([hit(A, 1), hit(B, 1)], rels)
    assert repeated < diverse


def test_percentile_interpolates() -> None:
    assert percentile([10, 20, 30, 40], 50) == 25
    assert percentile([5], 95) == 5
    assert percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 100], 95) == 20
    assert math.isnan(percentile([], 50))


# ---------------------------------------------------------------- loading


def test_filters_from_dict() -> None:
    assert filters_from_dict({}) is None
    f = filters_from_dict({"fiscal_years": [2023], "firm_ids": ["001234"]})
    assert f == SearchFilters(fiscal_years=(2023,), firm_ids=("001234",))
    with pytest.raises(ValueError):
        filters_from_dict({"sector": ["Utilities"]})


def test_parse_item_rejects_bad_type_and_empty_relevant() -> None:
    with pytest.raises(ValueError):
        parse_item(item_row(type="vibes"))
    with pytest.raises(ValueError):
        parse_item(item_row(relevant=[]))


def test_golden_set_is_well_formed() -> None:
    items = load_golden(GOLDEN_PATH)
    assert len(items) == 50
    assert set(Counter(i.type for i in items)) == set(TYPES)
    for i in items:
        for r in i.relevant:
            assert len(r.sha256) == 64 and len(r.firm_id) == 6
            assert r.pages and all(p >= 1 for p in r.pages)
        if i.type == "company":
            assert i.filters is not None and i.filters.firm_ids
        if i.type == "multi":
            assert len({r.sha256 for r in i.relevant}) >= 2


def test_golden_set_caps_items_per_company() -> None:
    per_firm = Counter(
        r.firm_id for i in load_golden(GOLDEN_PATH) if i.type != "multi" for r in i.relevant
    )
    assert max(per_firm.values()) <= 2


# ---------------------------------------------------------------- harness with a stub search


def stub_search(table: dict[str, list[Hit]]):
    calls: list[tuple] = []

    def search(query: str, filters: SearchFilters | None = None, k: int = 10, rerank: bool = True) -> list[Hit]:
        calls.append((query, filters, k, rerank))
        if query == "boom":
            raise RuntimeError("index offline")
        return table.get(query, [])[:k]

    search.calls = calls  # type: ignore[attr-defined]
    return search


def test_evaluate_item_passes_filters_and_flags() -> None:
    item = parse_item(item_row(query="q", filters={"fiscal_years": [2023]}))
    search = stub_search({"q": [hit(A, 5)]})
    res = evaluate_item(item, search, k=7, rerank=False)
    assert search.calls == [("q", SearchFilters(fiscal_years=(2023,)), 7, False)]
    assert res.metrics["recall@5"] == 1.0 and res.metrics["mrr@10"] == 1.0
    assert res.returned[0]["relevant"] is True


def test_evaluate_item_records_errors_as_zero() -> None:
    res = evaluate_item(parse_item(item_row(query="boom")), stub_search({}), k=10, rerank=True)
    assert res.error == "RuntimeError: index offline"
    assert res.metrics["recall@10"] == 0.0


def test_run_eval_report_breakdown_and_worst(tmp_path: Path) -> None:
    items = [
        parse_item(item_row(id="good", query="good")),
        parse_item(item_row(id="miss", query="miss", type="semantic")),
        parse_item(item_row(id="late", query="late", type="semantic")),
    ]
    search = stub_search({
        "good": [hit(A, 5)],
        "miss": [hit(B, 5)] * 3,
        "late": [hit(B, 1)] * 6 + [hit(A, 5)],
    })
    report = run_eval(items, search, k=10, n_worst=2)

    assert report["n"] == 3 and report["errors"] == 0
    assert report["by_type"]["lexical"]["recall@5"] == 1.0
    assert report["by_type"]["semantic"]["n"] == 2
    assert report["by_type"]["semantic"]["recall@5"] == 0.0
    assert report["by_type"]["semantic"]["recall@10"] == 0.5
    assert [w["id"] for w in report["worst"]] == ["miss", "late"]
    assert report["worst"][0]["returned"][0]["sha256"] == B[:12]

    meta = {"run_at": "20230101T000000Z"}
    path = write_report(report, meta, tmp_path)
    assert path.name == "20230101T000000Z.json"
    assert json.loads(path.read_text())["meta"] == meta
    assert "ALL" in format_table(report)


def test_build_report_handles_empty_input() -> None:
    report = build_report([])
    assert report["n"] == 0 and report["by_type"] == {}
