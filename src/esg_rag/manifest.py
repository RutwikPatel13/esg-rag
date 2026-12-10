"""SQLite catalog of firms and candidate report URLs.

Every stage (probe, fetch, verify, parse, index) reads and updates rows here,
so re-running a stage skips work that is already done.
"""

import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS firms (
    firm_id     TEXT    NOT NULL,   -- Compustat GVKEY, zero-padded to 6 chars
    fiscal_year INTEGER NOT NULL,
    name        TEXT    NOT NULL,
    sp_index    TEXT    NOT NULL,   -- SP=500, MD=MidCap 400, SM=SmallCap 600, EX=outside the 1500
    PRIMARY KEY (firm_id, fiscal_year)
);

-- One row per (firm, year, url). The same URL can appear under several firms;
-- that is a known defect of the 2024 matching and is resolved at verification.
CREATE TABLE IF NOT EXISTS candidates (
    id             INTEGER PRIMARY KEY,
    firm_id        TEXT    NOT NULL,
    fiscal_year    INTEGER NOT NULL,
    url            TEXT    NOT NULL,
    source         TEXT    NOT NULL,                -- e.g. legacy_2024
    status         TEXT    NOT NULL DEFAULT 'new',  -- new | live | not_pdf | dead | blocked | retry
    http_status    INTEGER,
    content_type   TEXT,
    content_length INTEGER,                         -- full file size in bytes, when the server says
    final_url      TEXT,                            -- after redirects
    error          TEXT,
    checked_at     TEXT,
    UNIQUE (firm_id, fiscal_year, url),
    FOREIGN KEY (firm_id, fiscal_year) REFERENCES firms (firm_id, fiscal_year)
);

-- One row per distinct PDF, keyed by content hash. The PDF itself is not kept;
-- the parsed IR at ir_path is the source of truth for every later stage.
CREATE TABLE IF NOT EXISTS documents (
    sha256         TEXT PRIMARY KEY,
    bytes          INTEGER NOT NULL,
    page_count     INTEGER,
    text_chars     INTEGER,
    pages_need_ocr INTEGER,   -- pages with images but almost no extractable text
    table_count    INTEGER,
    toc_entries    INTEGER,
    pdf_title      TEXT,
    pdf_created    TEXT,
    parser         TEXT,
    ir_path        TEXT,       -- relative to DATA_DIR
    parsed_at      TEXT
);

-- Which firm-years a document really belongs to, decided by esg_rag.verify.
-- The index serves only 'accepted' rows.
CREATE TABLE IF NOT EXISTS doc_firms (
    sha256      TEXT    NOT NULL REFERENCES documents (sha256),
    firm_id     TEXT    NOT NULL,
    fiscal_year INTEGER NOT NULL,
    url         TEXT    NOT NULL,   -- the candidate URL, used for citations
    verdict     TEXT    NOT NULL,   -- accepted | rejected | uncertain
    score       REAL,
    report_year INTEGER,            -- year the report covers, as detected
    reasons     TEXT,               -- JSON list of short strings
    verified_at TEXT,
    PRIMARY KEY (sha256, firm_id, fiscal_year),
    FOREIGN KEY (firm_id, fiscal_year) REFERENCES firms (firm_id, fiscal_year)
);

-- FY2024+ firms are keyed on SEC CIK: firm_id = 'cik' + 10-digit CIK, which
-- cannot collide with a 6-char GVKEY. Their identifiers live beside `firms`
-- rather than in it, because existing code inserts into `firms` positionally.
CREATE TABLE IF NOT EXISTS firm_identifiers (
    firm_id     TEXT    NOT NULL,
    fiscal_year INTEGER NOT NULL,
    cik         INTEGER,
    ticker      TEXT,
    cusip       TEXT,
    isin        TEXT,
    lei         TEXT,
    PRIMARY KEY (firm_id, fiscal_year),
    FOREIGN KEY (firm_id, fiscal_year) REFERENCES firms (firm_id, fiscal_year)
);
CREATE VIEW IF NOT EXISTS firm_details AS
    SELECT f.*, i.cik, i.ticker, i.cusip, i.isin, i.lei
    FROM firms f LEFT JOIN firm_identifiers i USING (firm_id, fiscal_year);

-- Which N-PORT filing each year's index list came from (esg_rag.constituents).
CREATE TABLE IF NOT EXISTS constituent_sources (
    fiscal_year INTEGER NOT NULL,
    sp_index    TEXT    NOT NULL,   -- SP | MD | SM
    fund        TEXT    NOT NULL,   -- IVV | IJH | IJR
    series_id   TEXT,
    period      TEXT    NOT NULL,   -- N-PORT repPdDate used, nearest on or before Dec 31
    accession   TEXT    NOT NULL,
    url         TEXT    NOT NULL,
    holdings    INTEGER,            -- all positions in the filing
    equities    INTEGER,            -- common stock kept
    mapped      INTEGER,            -- equities with a CIK
    wiki_check  TEXT,               -- JSON summary of the optional Wikipedia cross-check
    loaded_at   TEXT,
    PRIMARY KEY (fiscal_year, sp_index)
);

-- Every common-stock holding of the year's snapshot, mapped to a CIK or not.
-- Unmapped rows (cik NULL) are the firms missing from `firms` for that year.
CREATE TABLE IF NOT EXISTS constituents (
    fiscal_year INTEGER NOT NULL,
    sp_index    TEXT    NOT NULL,
    name        TEXT    NOT NULL,
    cusip       TEXT,
    isin        TEXT,
    ticker      TEXT,
    lei         TEXT,
    value_usd   REAL,
    cik         INTEGER,
    map_method  TEXT,               -- ticker | name | NULL (unmapped)
    firm_id     TEXT                -- the cik firm_id when mapped
);
CREATE INDEX IF NOT EXISTS constituents_year ON constituents (fiscal_year, sp_index);

-- Legacy GVKEY firm_ids (FY2022/23) linked to CIK firm_ids (FY2024+), matched
-- offline by name. method: name_exact | name_prefix | name_fuzzy | manual.
-- Re-runs replace every row except 'manual' ones.
CREATE TABLE IF NOT EXISTS firm_links (
    legacy_id   TEXT NOT NULL,
    firm_id     TEXT NOT NULL,
    method      TEXT NOT NULL,
    confidence  REAL NOT NULL,      -- 0..1
    legacy_name TEXT,
    name        TEXT,
    linked_at   TEXT,
    PRIMARY KEY (legacy_id, firm_id)
);

-- Non-PDF pages found by discovery (ESG hubs, report landing pages), kept per
-- firm for a later crawler. status: new | crawled | dead.
CREATE TABLE IF NOT EXISTS firm_pages (
    firm_id  TEXT NOT NULL,
    url      TEXT NOT NULL,
    title    TEXT,
    source   TEXT NOT NULL,         -- e.g. exa_202610
    score    REAL,
    evidence TEXT,                  -- JSON: scoring reasons, raw title, published date
    status   TEXT NOT NULL DEFAULT 'new',
    found_at TEXT,
    PRIMARY KEY (firm_id, url)
);
"""

# Columns added after the first release of a table: (table, column, type).
MIGRATIONS = [
    ("candidates", "sha256", "TEXT"),
    ("candidates", "fetch_status", "TEXT"),  # fetched | not_pdf | fetch_failed | parse_failed
    ("candidates", "fetch_error", "TEXT"),
    # Discovery evidence (esg_rag.discover): the search result's title, and a
    # JSON object with the score, its reasons, the year evidence and the raw result.
    ("candidates", "title", "TEXT"),
    ("candidates", "evidence", "TEXT"),
]


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    for table, column, kind in MIGRATIONS:
        existing = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
        if column not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")
    conn.commit()
    return conn
