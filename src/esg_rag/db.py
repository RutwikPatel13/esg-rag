"""Postgres schema for the search index (pgvector + full-text search).

    docker-compose up -d db                       # see docker-compose.yml
    python -c "from esg_rag.db import connect, ensure_schema; ensure_schema(connect())"

Postgres is a *derived, rebuildable view*: data/manifest.sqlite and the chunk
files under data/chunks/ are the source of truth, and `python -m esg_rag.index`
can rebuild every table here from them. Nothing in this database is edited by
hand or written by any other stage.

Chunk rows are stored once per (chunk, firm, fiscal year), not once per chunk.
A PDF can legitimately belong to several firm-years (a parent and subsidiary
filing one report, or one report covering two fiscal years), and the breadcrumb
that is embedded and full-text indexed names the firm and year. Denormalising
firm_id / fiscal_year / sp_index onto the chunk row also lets the HNSW scan and
the full-text scan apply filters on the row itself, without a join.

Connection string: DATABASE_URL, default postgresql://esg:esg@localhost:5433/esg.
"""

import os

import psycopg
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo
from pgvector.psycopg import register_vector

DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://esg:esg@localhost:5433/esg")
EMBED_DIM = 384  # BAAI/bge-small-en-v1.5; changing models to another size needs a schema rebuild

# Why 'english' and not 'simple': stemming lets "targets"/"target" and
# "emissions"/"emission" match, which matters more for recall here than exact
# surface forms. The default parser keeps the domain tokens intact under it:
# "Scope 3" -> 'scope' '3', "SBTi" -> 'sbti', "RE100" -> 're100' (numword, not
# stemmed), "TCFD" -> 'tcfd', and "net-zero" -> 'net-zero' 'net' 'zero' (the
# compound plus its parts, so "net zero" and "net-zero" both match). Costs:
# stop words ("us", "it", "all") are dropped, Porter does not strip the plural
# from acronyms ("PPAs" stays 'ppas'; search.py adds the plural variant at
# query time), and "Scope3" written without a space is a different token.
TS_CONFIG = "english"

SCHEMA = f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS firms (
    firm_id     text    NOT NULL,   -- Compustat GVKEY, zero-padded to 6 chars
    fiscal_year integer NOT NULL,
    name        text    NOT NULL,
    sp_index    text    NOT NULL,   -- SP | MD | SM | EX
    PRIMARY KEY (firm_id, fiscal_year)
);

CREATE TABLE IF NOT EXISTS documents (
    sha256     text PRIMARY KEY,
    page_count integer,
    pdf_title  text,
    -- Fingerprint of the chunk file and firm mappings last loaded; index.py
    -- skips a document whose fingerprint is unchanged.
    chunk_sig  text,
    indexed_at timestamptz
);

-- Accepted document -> firm-year mappings (or, with --include-unverified, the
-- unverified candidate mappings). url is the citation link.
CREATE TABLE IF NOT EXISTS doc_firms (
    sha256      text    NOT NULL REFERENCES documents (sha256) ON DELETE CASCADE,
    firm_id     text    NOT NULL,
    fiscal_year integer NOT NULL,
    url         text    NOT NULL,
    source      text    NOT NULL,   -- accepted | unverified
    PRIMARY KEY (sha256, firm_id, fiscal_year),
    FOREIGN KEY (firm_id, fiscal_year) REFERENCES firms (firm_id, fiscal_year)
);

CREATE TABLE IF NOT EXISTS parents (
    parent_id    text PRIMARY KEY,
    sha256       text    NOT NULL REFERENCES documents (sha256) ON DELETE CASCADE,
    section_path text[]  NOT NULL,
    page_start   integer NOT NULL,
    page_end     integer NOT NULL,
    text         text    NOT NULL
);
CREATE INDEX IF NOT EXISTS parents_sha256 ON parents (sha256);

CREATE TABLE IF NOT EXISTS chunks (
    id             bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    chunk_id       text    NOT NULL,
    sha256         text    NOT NULL,
    firm_id        text    NOT NULL,
    fiscal_year    integer NOT NULL,
    sp_index       text    NOT NULL,
    seq            integer NOT NULL,
    kind           text    NOT NULL,
    section_path   text[]  NOT NULL,
    page_start     integer NOT NULL,
    page_end       integer NOT NULL,
    token_estimate integer NOT NULL,
    parent_id      text    NOT NULL REFERENCES parents (parent_id) ON DELETE CASCADE,
    breadcrumb     text    NOT NULL,
    text           text    NOT NULL,
    -- Breadcrumb at weight A so a query naming a firm or section ranks chunks
    -- under it first; body at B. Generated, so it can never drift from text.
    tsv tsvector GENERATED ALWAYS AS (
        setweight(to_tsvector('{TS_CONFIG}', breadcrumb), 'A') ||
        setweight(to_tsvector('{TS_CONFIG}', text), 'B')
    ) STORED,
    embedding      vector({EMBED_DIM}),
    embed_model    text,   -- model that produced embedding; a change triggers re-embedding
    UNIQUE (chunk_id, firm_id, fiscal_year),
    FOREIGN KEY (sha256, firm_id, fiscal_year)
        REFERENCES doc_firms (sha256, firm_id, fiscal_year) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS chunks_tsv ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_fiscal_year ON chunks (fiscal_year);
CREATE INDEX IF NOT EXISTS chunks_firm_id ON chunks (firm_id);
CREATE INDEX IF NOT EXISTS chunks_sp_index ON chunks (sp_index);
CREATE INDEX IF NOT EXISTS chunks_sha256 ON chunks (sha256);
"""

# Kept out of SCHEMA: building HNSW over an already-loaded table is several
# times faster than maintaining it row by row during a bulk embed, so index.py
# may drop it before a large embedding run and calls this again afterwards.
VECTOR_INDEX = "chunks_embedding_hnsw"
VECTOR_INDEX_SQL = f"""
CREATE INDEX IF NOT EXISTS {VECTOR_INDEX} ON chunks
USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 128)
"""


def connect(url: str | None = None, autocommit: bool = False) -> psycopg.Connection:
    conn = psycopg.connect(url or DATABASE_URL, autocommit=autocommit, connect_timeout=3)
    try:
        register_vector(conn)
    except psycopg.ProgrammingError:
        # The vector type does not exist until ensure_schema has run once.
        conn.rollback()
        with psycopg.connect(url or DATABASE_URL, autocommit=True) as boot:
            boot.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(conn)
    return conn


def ensure_schema(conn: psycopg.Connection) -> None:
    """Create every table and index except HNSW. Idempotent."""
    with conn.transaction():
        conn.execute(SCHEMA)


def ensure_vector_index(conn: psycopg.Connection) -> None:
    with conn.transaction():
        # The build is memory-bound; this keeps it in RAM (compose sets 1 GB).
        conn.execute("SET LOCAL maintenance_work_mem = '1GB'")
        conn.execute(VECTOR_INDEX_SQL)


def drop_vector_index(conn: psycopg.Connection) -> None:
    with conn.transaction():
        conn.execute(f"DROP INDEX IF EXISTS {VECTOR_INDEX}")


def ensure_database(url: str) -> None:
    """Create the database named in url if it does not exist (tests use esg_test)."""
    params = conninfo_to_dict(url)
    name = params["dbname"]
    admin = make_conninfo(url, dbname="postgres")
    with psycopg.connect(admin, autocommit=True, connect_timeout=3) as conn:
        if conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,)).fetchone() is None:
            conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))


def reachable(url: str | None = None) -> bool:
    """True if Postgres answers; tests use this to skip instead of fail."""
    try:
        with psycopg.connect(url or DATABASE_URL, connect_timeout=2) as conn:
            conn.execute("SELECT 1")
        return True
    except psycopg.OperationalError:
        return False
