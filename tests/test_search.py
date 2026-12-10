"""Search tests: fusion/capping/query building without a DB, then retrieval
over the test_index fixture corpus (skipped without Postgres). Fake embedder
and reranker, so no model download."""

from collections.abc import Iterable, Iterator
from pathlib import Path

import psycopg
import pytest

from esg_rag import db, index, search
from esg_rag.models import Hit, SearchFilters
from esg_rag.search import build_tsqueries, cap_per_group, dedupe, filter_clause, rrf
from test_index import SHA_A, SHA_A24, FakeEmbedder, build_fixture, pg_url  # noqa: F401  (pg_url is a fixture)


# ---------------------------------------------------------------- pure helpers


def test_rrf_rewards_agreement_and_uses_k60() -> None:
    fused = dict(rrf([["a", "b", "c"], ["c", "a"]]))
    assert fused["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert fused["c"] == pytest.approx(1 / 63 + 1 / 61)
    assert fused["b"] == pytest.approx(1 / 62)
    assert [k for k, _ in rrf([["a", "b", "c"], ["c", "a"]])] == ["a", "c", "b"]
    assert rrf([[], []]) == []


def test_cap_per_group_and_dedupe_keep_order() -> None:
    items = [("d1", 1), ("d1", 2), ("d2", 3), ("d1", 4), ("d1", 5), ("d2", 6)]
    assert cap_per_group(items, key=lambda x: x[0], cap=3) == [items[i] for i in (0, 1, 2, 3, 5)]
    assert cap_per_group(items, key=lambda x: x[0], cap=1) == [("d1", 1), ("d2", 3)]
    assert dedupe(items, key=lambda x: x[0]) == [("d1", 1), ("d2", 3)]


def test_filter_clause_is_shared_and_skips_empty() -> None:
    assert filter_clause(None) == ("", {})
    assert filter_clause(SearchFilters(fiscal_years=(), firm_ids=None)) == ("", {})
    sql, params = filter_clause(SearchFilters(fiscal_years=(2023,), firm_ids=("000001",), sp_indexes=("SP", "MD")))
    assert sql == (
        " AND c.fiscal_year = ANY(%(f_fiscal_year)s) AND c.firm_id = ANY(%(f_firm_id)s)"
        " AND c.sp_index = ANY(%(f_sp_index)s)"
    )
    assert params == {"f_fiscal_year": [2023], "f_firm_id": ["000001"], "f_sp_index": ["SP", "MD"]}


def test_build_tsqueries() -> None:
    assert build_tsqueries([]) is None
    all_terms, most_terms, any_term = build_tsqueries(["net-zero", "net", "zero", "2050"])
    # The compound is optional in the required tiers, its parts are required.
    assert all_terms == "('2050') & ('net' | 'nets') & ('zero' | 'zeros')"
    assert most_terms == (
        "(('net' | 'nets') & ('zero' | 'zeros')) | (('2050') & ('zero' | 'zeros')) | (('2050') & ('net' | 'nets'))"
    )
    assert "'net-zero'" in any_term
    all_terms, most_terms, _ = build_tsqueries(["ppas", "gas"])
    assert all_terms == "('gas' | 'gass') & ('ppas' | 'ppa')"
    assert most_terms is None  # with two terms, "all but one" is just "any"
    assert build_tsqueries(["o'neil"])[0] == "('o''neil' | 'o''neils')"


def test_format_hit() -> None:
    h = Hit("c", "s", "000001", "Acme", 2023, ("Climate",), 4, 5, "text", "body", "parent", "https://x/r.pdf", 1.5, 2, None)
    out = search.format_hit(1, h)
    assert "Acme › FY2023 › Climate" in out and "pp. 4-5" in out and "https://x/r.pdf#page=4" in out
    assert "dense #-" in out


# ---------------------------------------------------------------- with Postgres


class FakeReranker:
    """Scores by how many query words a passage contains."""

    def rerank(self, query: str, documents: Iterable[str], batch_size: int = 64) -> Iterator[float]:
        words = set(query.lower().split())
        return (float(sum(w in d.lower() for w in words)) for d in documents)


@pytest.fixture
def corpus(tmp_path: Path, pg_url: str, monkeypatch: pytest.MonkeyPatch) -> Iterator[psycopg.Connection]:  # noqa: F811
    data_dir, manifest = build_fixture(tmp_path)
    index.run(data_dir=data_dir, manifest_path=manifest, database_url=pg_url, include_unverified=True)
    monkeypatch.setattr(db, "DATABASE_URL", pg_url)
    monkeypatch.setattr(search, "_conn", None)
    monkeypatch.setattr(search, "get_embedder", lambda model_name=index.EMBED_MODEL: FakeEmbedder())
    monkeypatch.setattr(search, "get_reranker", lambda model_name=search.RERANK_MODEL: FakeReranker())
    yield search.get_conn()
    search.get_conn().close()


def _rows(conn: psycopg.Connection, ids: list[int]) -> list[tuple]:
    return conn.execute("SELECT fiscal_year, firm_id, text FROM chunks WHERE id = ANY(%s)", (ids,)).fetchall()


def test_lexical_finds_domain_terms(corpus: psycopg.Connection) -> None:
    def texts(q: str) -> list[str]:
        return [r[2] for r in _rows(corpus, search.lexical_ids(corpus, q, None))]

    assert any("SBTi" in t for t in texts("SBTi validated"))
    assert any("PPAs" in t for t in texts("PPA"))  # acronym plural variant
    assert any("net-zero" in t for t in texts("net zero"))  # parts of the hyphenated compound
    assert texts("the of and") == []  # stop words only


def test_lexical_ranks_all_terms_above_any_term(corpus: psycopg.Connection) -> None:
    ids = search.lexical_ids(corpus, "Scope 3 emissions reduction target", None)
    first = corpus.execute("SELECT text FROM chunks WHERE id = %s", (ids[0],)).fetchone()[0]
    assert first.startswith("Our Scope 3 emissions reduction target")
    assert len(ids) > 1  # the any-term tier topped the list up


@pytest.mark.parametrize(
    "filters",
    [SearchFilters(fiscal_years=(2024,)), SearchFilters(firm_ids=("000003",)), SearchFilters(sp_indexes=("SM",))],
)
def test_both_retrievers_respect_the_same_filters(corpus: psycopg.Connection, filters: SearchFilters) -> None:
    for retrieve in (search.lexical_ids, search.dense_ids):
        rows = _rows(corpus, retrieve(corpus, "Scope 3 emissions net-zero", filters))
        assert rows, retrieve.__name__
        for year, firm, _ in rows:
            assert not filters.fiscal_years or year in filters.fiscal_years
            assert not filters.firm_ids or firm in filters.firm_ids
            assert not filters.sp_indexes or firm == "000003"


def test_search_returns_capped_cited_hits(corpus: psycopg.Connection) -> None:
    hits = search.search("Scope 3 supplier emissions", k=10, rerank=False)
    assert hits
    per_doc: dict[str, int] = {}
    for h in hits:
        per_doc[h.sha256] = per_doc.get(h.sha256, 0) + 1
        assert h.url.startswith("https://") and h.parent_text and h.firm_name
        assert h.lexical_rank is not None or h.dense_rank is not None
    assert per_doc[SHA_A] == search.MAX_PER_DOC  # 5 Scope 3 chunks in doc A, capped
    assert SHA_A24 in per_doc
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_rerank_reorders_by_cross_encoder(corpus: psycopg.Connection) -> None:
    hits = search.search("supplier surveys data quality", k=3, rerank=True)
    assert hits[0].text.startswith("Scope 3 data quality improved through supplier surveys")
    assert hits[0].score == 4.0  # the fake reranker's score, not RRF


def test_search_with_filters(corpus: psycopg.Connection) -> None:
    hits = search.search("emissions", SearchFilters(fiscal_years=(2024,)), rerank=False)
    assert hits and all(h.fiscal_year == 2024 for h in hits)


def test_rerank_input_truncates_only_when_asked() -> None:
    from esg_rag.search import rerank_input

    assert rerank_input("Acme › FY2023", "x" * 50, max_chars=0) == "Acme › FY2023\n" + "x" * 50
    assert rerank_input("Acme › FY2023", "x" * 50, max_chars=20) == ("Acme › FY2023\n" + "x" * 50)[:20]
