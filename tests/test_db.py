"""Schema tests. Postgres ones use a separate database (TEST_DATABASE_URL,
default esg_test on the compose server) and skip when it is unreachable."""

import os
from collections.abc import Iterator

import psycopg
import pytest
from psycopg.conninfo import make_conninfo

from esg_rag import db

TEST_URL = os.environ.get("TEST_DATABASE_URL", make_conninfo(db.DATABASE_URL, dbname="esg_test"))


def test_schema_text_mentions_required_indexes() -> None:
    assert "USING gin (tsv)" in db.SCHEMA
    assert "hnsw (embedding vector_cosine_ops)" in db.VECTOR_INDEX_SQL
    assert f"vector({db.EMBED_DIM})" in db.SCHEMA
    for col in ("fiscal_year", "firm_id", "sp_index"):
        assert f"ON chunks ({col})" in db.SCHEMA


@pytest.fixture
def pg() -> Iterator[psycopg.Connection]:
    if not db.reachable(make_conninfo(TEST_URL, dbname="postgres")):
        pytest.skip("Postgres not reachable (docker-compose up -d db)")
    db.ensure_database(TEST_URL)
    conn = db.connect(TEST_URL, autocommit=True)
    conn.execute("DROP TABLE IF EXISTS chunks, parents, doc_firms, documents, firms CASCADE")
    db.ensure_schema(conn)
    yield conn
    conn.close()


def _seed_one_chunk(pg: psycopg.Connection, crumb: str, text: str) -> None:
    pg.execute("INSERT INTO firms VALUES ('000001', 2023, 'Acme', 'SP')")
    pg.execute("INSERT INTO documents (sha256) VALUES ('s1')")
    pg.execute("INSERT INTO doc_firms VALUES ('s1', '000001', 2023, 'http://x/r.pdf', 'accepted')")
    pg.execute("INSERT INTO parents VALUES ('s1-p0000', 's1', '{}', 1, 1, 'parent')")
    pg.execute(
        """INSERT INTO chunks (chunk_id, sha256, firm_id, fiscal_year, sp_index, seq, kind, section_path,
               page_start, page_end, token_estimate, parent_id, breadcrumb, text)
           VALUES ('s1-00000', 's1', '000001', 2023, 'SP', 0, 'text', '{}', 1, 1, 10, 's1-p0000', %s, %s)""",
        (crumb, text),
    )


def test_ensure_schema_is_idempotent(pg: psycopg.Connection) -> None:
    db.ensure_schema(pg)
    db.ensure_vector_index(pg)
    db.ensure_vector_index(pg)
    names = {r[0] for r in pg.execute("SELECT indexname FROM pg_indexes WHERE tablename = 'chunks'")}
    assert {db.VECTOR_INDEX, "chunks_tsv", "chunks_fiscal_year", "chunks_firm_id", "chunks_sp_index"} <= names


def test_breadcrumb_weighted_above_body(pg: psycopg.Connection) -> None:
    _seed_one_chunk(pg, "Acme › FY2023 › Climate (p. 1)", "We buy renewable power.")
    weights = dict(pg.execute("SELECT lexeme, weights[1] FROM chunks, unnest(tsv)").fetchall())
    assert weights["climat"] == "A"
    assert weights["renew"] == "B"


@pytest.mark.parametrize(
    "query",
    ["Scope 3", "SBTi", "RE100", "TCFD", "net-zero", "net zero", "methane intensity"],
)
def test_domain_terms_stay_searchable(pg: psycopg.Connection, query: str) -> None:
    _seed_one_chunk(
        pg,
        "Acme › FY2023 › Climate (p. 1)",
        "Our Scope 3 target is SBTi-validated; we joined RE100, report per TCFD, aim for net-zero, "
        "and cut methane intensity.",
    )
    hit = pg.execute(f"SELECT count(*) FROM chunks WHERE tsv @@ plainto_tsquery('{db.TS_CONFIG}', %s)", (query,))
    assert hit.fetchone()[0] == 1


def test_dropping_a_mapping_cascades_to_chunks(pg: psycopg.Connection) -> None:
    _seed_one_chunk(pg, "Acme › FY2023 (p. 1)", "text")
    pg.execute("DELETE FROM doc_firms")
    assert pg.execute("SELECT count(*) FROM chunks").fetchone()[0] == 0
    pg.execute("DELETE FROM documents")
    assert pg.execute("SELECT count(*) FROM parents").fetchone()[0] == 0
