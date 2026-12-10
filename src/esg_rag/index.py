"""Load chunk files into Postgres and embed them.

    python -m esg_rag.index                       # sync + embed everything pending
    python -m esg_rag.index --include-unverified  # DEV ONLY: also use unverified candidate mappings
    python -m esg_rag.index --skip-embed          # sync rows, embed later
    python -m esg_rag.index --rebuild             # drop and rebuild the whole index

Reads (never writes) data/manifest.sqlite: firms, documents, and doc_firms rows
with verdict='accepted'. Only documents with an accepted firm are indexed. For
each such document it reads data/chunks/<sha[:2]>/<sha>.jsonl.gz, gives every
chunk a breadcrumb ("Firm › FY2023 › Section › Sub (p. 12)"), and stores one
row per (chunk, firm-year) in Postgres (see db.py for why).

Resumable and idempotent:
  - a document whose chunk file and firm mappings are unchanged is skipped
    (fingerprint in documents.chunk_sig);
  - an upsert keeps an existing embedding when breadcrumb and text are unchanged;
  - embedding commits per batch, so an interrupted run continues where it
    stopped; rows embedded by a different model (embed_model) are re-embedded.

Env: DATABASE_URL, ESG_RAG_EMBED_MODEL (default ollama/snowflake-arctic-embed:33m,
which needs `ollama serve`; a plain fastembed name such as BAAI/bge-small-en-v1.5
runs on the CPU instead), OLLAMA_HOST, FASTEMBED_CACHE_PATH (default ~/.cache/fastembed),
ESG_RAG_EMBED_BACKEND (default "ollama"; "fastembed" serves an ollama/* model
from its identical fastembed export on the CPU, for hosts without Ollama, while
rows keep the ollama/* label so nothing is re-embedded).
"""

import argparse
import hashlib
import os
import sqlite3
import time
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import psycopg

from esg_rag import db
from esg_rag.config import DATA_DIR, MANIFEST_PATH
from esg_rag.models import Chunk, Parent, chunk_file_path, read_chunk_file

if TYPE_CHECKING:
    import numpy as np
    from fastembed import TextEmbedding

EMBED_MODEL = os.environ.get("ESG_RAG_EMBED_MODEL", "ollama/snowflake-arctic-embed:33m")
MODEL_CACHE = os.environ.get("FASTEMBED_CACHE_PATH", str(Path.home() / ".cache" / "fastembed"))
DB_BATCH = 256  # rows fetched, embedded and committed together
# Rows per ONNX forward pass. Small batches of similar length (rows are
# sorted below) waste little compute on padding; measured faster than 64.
EMBED_BATCH = 16
# Drop HNSW for a bulk embed above this many pending rows (and > half the
# table): rebuilding it once afterwards beats updating the graph per row.
BULK_REINDEX_MIN = 20_000
# Bump when breadcrumb() changes, so every document's fingerprint changes.
BREADCRUMB_VERSION = "1"
SEP = " › "


@dataclass(frozen=True)
class Mapping:
    sha256: str
    firm_id: str
    fiscal_year: int
    url: str
    source: str  # accepted | unverified


# ---------------------------------------------------------------- pure helpers


def breadcrumb(firm_name: str, fiscal_year: int, section_path: tuple[str, ...], page: int) -> str:
    """'Apple Inc › FY2023 › Climate › Emissions (p. 12)'.

    Prepended to the chunk for embedding and indexed at full-text weight A, so
    a chunk that says only "we cut it 12%" still carries who, when and what.
    """
    parts = [firm_name, f"FY{fiscal_year}", *(s.strip() for s in section_path if s.strip())]
    return f"{SEP.join(parts)} (p. {page})"


def pg_text(s: str) -> str:
    """Postgres text cannot hold NUL; some PDFs leak it into extracted text."""
    return s.replace("\x00", "")


def embed_input(crumb: str, text: str) -> str:
    return f"{crumb}\n{text}"


def doc_signature(chunk_file: Path, mappings: list[Mapping], firms: dict[tuple[str, int], tuple[str, str]]) -> str:
    """Fingerprint of everything a document's rows are derived from.

    Includes firm name and index because they go into the breadcrumb and the
    filter columns; the file's size+mtime stands in for its content hash
    (the chunker replaces files atomically, so mtime changes on every rewrite).
    """
    st = chunk_file.stat()
    parts = [BREADCRUMB_VERSION, str(st.st_size), str(st.st_mtime_ns)]
    for m in sorted(mappings, key=lambda m: (m.firm_id, m.fiscal_year)):
        name, sp = firms[(m.firm_id, m.fiscal_year)]
        parts += [m.firm_id, str(m.fiscal_year), name, sp, m.url, m.source]
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()


# ---------------------------------------------------------------- manifest (read-only)


def open_manifest(path: Path = MANIFEST_PATH) -> sqlite3.Connection:
    """Read-only: fetch and verify write to this file concurrently.

    as_uri() percent-encodes the path ('#' in the project path would otherwise
    end the URI).
    """
    conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=30)
    conn.row_factory = sqlite3.Row
    return conn


def load_mappings(conn: sqlite3.Connection, include_unverified: bool) -> list[Mapping]:
    rows = conn.execute(
        """
        SELECT df.sha256, df.firm_id, df.fiscal_year, df.url
        FROM doc_firms df JOIN documents d USING (sha256)
        WHERE df.verdict = 'accepted'
        """
    ).fetchall()
    out = [Mapping(r["sha256"], r["firm_id"], r["fiscal_year"], r["url"], "accepted") for r in rows]
    if include_unverified:
        # Only documents verify has not looked at yet: a 'rejected' verdict
        # must keep a document out even in dev mode.
        rows = conn.execute(
            """
            SELECT c.sha256, c.firm_id, c.fiscal_year, MIN(c.url) AS url
            FROM candidates c JOIN documents d ON d.sha256 = c.sha256
            WHERE c.fetch_status = 'fetched'
              AND c.sha256 NOT IN (SELECT sha256 FROM doc_firms)
            GROUP BY c.sha256, c.firm_id, c.fiscal_year
            """
        ).fetchall()
        out += [Mapping(r["sha256"], r["firm_id"], r["fiscal_year"], r["url"], "unverified") for r in rows]
    return out


# ---------------------------------------------------------------- sync


def sync_firms(pg: psycopg.Connection, sq: sqlite3.Connection) -> dict[tuple[str, int], tuple[str, str]]:
    firms = {(r["firm_id"], r["fiscal_year"]): (r["name"], r["sp_index"]) for r in sq.execute("SELECT * FROM firms")}
    with pg.transaction(), pg.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO firms (firm_id, fiscal_year, name, sp_index) VALUES (%s, %s, %s, %s)
            ON CONFLICT (firm_id, fiscal_year) DO UPDATE SET name = EXCLUDED.name, sp_index = EXCLUDED.sp_index
            """,
            [(f, y, n, sp) for (f, y), (n, sp) in firms.items()],
        )
    return firms


def sync_document(
    pg: psycopg.Connection,
    sha256: str,
    meta: sqlite3.Row | None,
    mappings: list[Mapping],
    firms: dict[tuple[str, int], tuple[str, str]],
    data_dir: Path,
) -> str:
    """Bring one document's rows in line with its sources. Returns what happened."""
    path = chunk_file_path(data_dir, sha256)
    with pg.transaction(), pg.cursor() as cur:
        cur.execute(
            """
            INSERT INTO documents (sha256, page_count, pdf_title) VALUES (%s, %s, %s)
            ON CONFLICT (sha256) DO UPDATE SET page_count = EXCLUDED.page_count, pdf_title = EXCLUDED.pdf_title
            RETURNING chunk_sig
            """,
            (sha256, meta["page_count"] if meta else None, pg_text(meta["pdf_title"] or "") or None if meta else None),
        )
        old_sig = cur.fetchone()[0]

        # Dropping a mapping cascades to that firm-year's chunk rows.
        keep = [(m.firm_id, m.fiscal_year) for m in mappings]
        cur.execute(
            """
            DELETE FROM doc_firms WHERE sha256 = %s
              AND (firm_id, fiscal_year) NOT IN (SELECT * FROM unnest(%s::text[], %s::int[]))
            """,
            (sha256, [k[0] for k in keep], [k[1] for k in keep]),
        )
        cur.executemany(
            """
            INSERT INTO doc_firms (sha256, firm_id, fiscal_year, url, source) VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (sha256, firm_id, fiscal_year) DO UPDATE SET url = EXCLUDED.url, source = EXCLUDED.source
            """,
            [(m.sha256, m.firm_id, m.fiscal_year, m.url, m.source) for m in mappings],
        )

        if not path.exists():
            # Not chunked yet (or no longer): mirror the source and index nothing.
            cur.execute("DELETE FROM chunks WHERE sha256 = %s", (sha256,))
            cur.execute("DELETE FROM parents WHERE sha256 = %s", (sha256,))
            cur.execute("UPDATE documents SET chunk_sig = NULL WHERE sha256 = %s", (sha256,))
            return "no_chunks"

        sig = doc_signature(path, mappings, firms)
        if sig == old_sig:
            return "unchanged"
        parents, chunks = read_chunk_file(path)
        _write_rows(cur, sha256, parents, chunks, mappings, firms)
        cur.execute("UPDATE documents SET chunk_sig = %s, indexed_at = now() WHERE sha256 = %s", (sig, sha256))
        return "loaded"


def _write_rows(
    cur: psycopg.Cursor,
    sha256: str,
    parents: list[Parent],
    chunks: list[Chunk],
    mappings: list[Mapping],
    firms: dict[tuple[str, int], tuple[str, str]],
) -> None:
    rows = []
    for m in mappings:
        name, sp = firms[(m.firm_id, m.fiscal_year)]
        for c in chunks:
            path = [pg_text(x) for x in c.section_path]
            crumb = breadcrumb(name, m.fiscal_year, tuple(path), c.page_start)
            rows.append(
                (c.chunk_id, sha256, m.firm_id, m.fiscal_year, sp, c.seq, c.kind, path,
                 c.page_start, c.page_end, c.token_estimate, c.parent_id, crumb, pg_text(c.text))
            )
    cur.execute(
        """
        DELETE FROM chunks WHERE sha256 = %s
          AND (chunk_id, firm_id, fiscal_year) NOT IN (SELECT * FROM unnest(%s::text[], %s::text[], %s::int[]))
        """,
        (sha256, [r[0] for r in rows], [r[2] for r in rows], [r[3] for r in rows]),
    )
    cur.executemany(
        """
        INSERT INTO parents (parent_id, sha256, section_path, page_start, page_end, text)
        VALUES (%s, %s, %s, %s, %s, %s)
        ON CONFLICT (parent_id) DO UPDATE SET section_path = EXCLUDED.section_path,
            page_start = EXCLUDED.page_start, page_end = EXCLUDED.page_end, text = EXCLUDED.text
        """,
        [(p.parent_id, sha256, [pg_text(x) for x in p.section_path], p.page_start, p.page_end, pg_text(p.text))
         for p in parents],
    )
    # SET expressions see the old row, so the CASEs keep an embedding only when
    # the text it was computed from is unchanged; otherwise it goes back to
    # NULL and embed_pending picks it up.
    cur.executemany(
        """
        INSERT INTO chunks (chunk_id, sha256, firm_id, fiscal_year, sp_index, seq, kind, section_path,
                            page_start, page_end, token_estimate, parent_id, breadcrumb, text)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (chunk_id, firm_id, fiscal_year) DO UPDATE SET
            embedding = CASE WHEN chunks.breadcrumb = EXCLUDED.breadcrumb AND chunks.text = EXCLUDED.text
                             THEN chunks.embedding END,
            embed_model = CASE WHEN chunks.breadcrumb = EXCLUDED.breadcrumb AND chunks.text = EXCLUDED.text
                               THEN chunks.embed_model END,
            sp_index = EXCLUDED.sp_index, seq = EXCLUDED.seq, kind = EXCLUDED.kind,
            section_path = EXCLUDED.section_path, page_start = EXCLUDED.page_start,
            page_end = EXCLUDED.page_end, token_estimate = EXCLUDED.token_estimate,
            parent_id = EXCLUDED.parent_id, breadcrumb = EXCLUDED.breadcrumb, text = EXCLUDED.text
        """,
        rows,
    )
    cur.execute("DELETE FROM parents WHERE sha256 = %s AND NOT (parent_id = ANY(%s))", (sha256, [p.parent_id for p in parents]))


def sync(pg: psycopg.Connection, sq: sqlite3.Connection, data_dir: Path, include_unverified: bool) -> dict[str, int]:
    firms = sync_firms(pg, sq)
    by_doc: dict[str, list[Mapping]] = defaultdict(list)
    for m in load_mappings(sq, include_unverified):
        by_doc[m.sha256].append(m)
    meta = {r["sha256"]: r for r in sq.execute("SELECT sha256, page_count, pdf_title FROM documents")}

    with pg.transaction():
        # Documents that lost every mapping (rejected, or dev mode switched
        # off) disappear with all their rows via ON DELETE CASCADE.
        removed = pg.execute("DELETE FROM documents WHERE NOT (sha256 = ANY(%s))", (list(by_doc),)).rowcount

    counts: dict[str, int] = defaultdict(int)
    counts["removed"] = removed
    for i, (sha, maps) in enumerate(sorted(by_doc.items()), 1):
        counts[sync_document(pg, sha, meta.get(sha), maps, firms, data_dir)] += 1
        if i % 100 == 0:
            print(f"  synced {i}/{len(by_doc)} documents", flush=True)
    return dict(counts)


# ---------------------------------------------------------------- embedding


OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
# Instruction prepended to queries (not passages) by retrieval models trained
# with asymmetric prompts. fastembed's query_embed does this itself for bge.
OLLAMA_QUERY_PREFIX = {
    "snowflake-arctic-embed": "Represent this sentence for searching relevant passages: ",
}


class OllamaEmbedder:
    """fastembed-compatible embed/query_embed backed by a local Ollama server.

    fastembed runs on the CPU only (its CoreML path gave no speedup on an M2);
    Ollama runs the model on the Apple GPU, ~9x faster on this corpus.
    """

    def __init__(self, model: str) -> None:
        import httpx  # deferred like fastembed: not needed by sync-only callers

        self.model = model
        self.client = httpx.Client(base_url=OLLAMA_URL, timeout=300)
        self.query_prefix = next((p for k, p in OLLAMA_QUERY_PREFIX.items() if model.startswith(k)), "")

    def _embed(self, texts: list[str]) -> list["np.ndarray"]:
        import numpy as np

        resp = self.client.post("/api/embed", json={"model": self.model, "input": texts, "truncate": True})
        resp.raise_for_status()
        vectors = [np.asarray(v, dtype=np.float32) for v in resp.json()["embeddings"]]
        if vectors and len(vectors[0]) != db.EMBED_DIM:
            raise SystemExit(f"{self.model} has dim {len(vectors[0])}, but the schema is vector({db.EMBED_DIM})")
        return vectors

    def embed(self, texts: list[str], batch_size: int = 32) -> Iterator["np.ndarray"]:
        for start in range(0, len(texts), batch_size):
            yield from self._embed(texts[start : start + batch_size])

    def query_embed(self, query: str) -> Iterator["np.ndarray"]:
        yield from self._embed([self.query_prefix + query])


EMBED_BACKEND = os.environ.get("ESG_RAG_EMBED_BACKEND", "ollama")
# Ollama model -> the same weights exported for fastembed. Checked on queries:
# cosine 1.0000 against Ollama's vectors when the prefix is added explicitly.
FASTEMBED_TWINS = {
    "snowflake-arctic-embed:33m": "snowflake/snowflake-arctic-embed-s",
}


class FastembedTwin:
    """An ollama/* model served by fastembed, with Ollama's query handling.

    fastembed's own query_embed for this model gave vectors at only ~0.87
    cosine to Ollama's, so queries go through plain embed() with the
    instruction prefix that OllamaEmbedder adds.
    """

    def __init__(self, ollama_model: str, model: "TextEmbedding | None" = None) -> None:
        if ollama_model not in FASTEMBED_TWINS:
            raise SystemExit(f"no fastembed equivalent known for ollama/{ollama_model}; add it to FASTEMBED_TWINS")
        if model is None:
            from fastembed import TextEmbedding

            model = TextEmbedding(FASTEMBED_TWINS[ollama_model], cache_dir=MODEL_CACHE)
        self.model = model
        self.query_prefix = next((p for k, p in OLLAMA_QUERY_PREFIX.items() if ollama_model.startswith(k)), "")

    def embed(self, texts: list[str], batch_size: int = 32) -> Iterator["np.ndarray"]:
        yield from self.model.embed(texts, batch_size=batch_size)

    def query_embed(self, query: str) -> Iterator["np.ndarray"]:
        yield from self.model.embed([self.query_prefix + query])


@lru_cache(maxsize=None)
def get_embedder(model_name: str = EMBED_MODEL, backend: str = EMBED_BACKEND) -> "TextEmbedding | OllamaEmbedder | FastembedTwin":
    """One model per process. Names starting with "ollama/" run on the GPU via
    Ollama, or on the CPU via fastembed when backend is "fastembed"."""
    if model_name.startswith("ollama/"):
        if backend == "fastembed":
            return FastembedTwin(model_name.removeprefix("ollama/"))
        return OllamaEmbedder(model_name.removeprefix("ollama/"))

    from fastembed import TextEmbedding  # deferred: heavy import, not needed by sync-only callers

    dims = {m["model"]: m["dim"] for m in TextEmbedding.list_supported_models()}
    if dims.get(model_name) != db.EMBED_DIM:
        raise SystemExit(f"{model_name} has dim {dims.get(model_name)}, but the schema is vector({db.EMBED_DIM})")
    return TextEmbedding(model_name, cache_dir=MODEL_CACHE)


def embed_pending(pg: psycopg.Connection, model_name: str = EMBED_MODEL, limit: int | None = None) -> dict[str, float]:
    """Embed rows with no embedding or one from another model; commit per batch.

    Expects an autocommit connection (see run()).
    """
    ids = [r[0] for r in pg.execute(
        "SELECT id FROM chunks WHERE embedding IS NULL OR embed_model IS DISTINCT FROM %s ORDER BY id",
        (model_name,),
    )]
    total = pg.execute("SELECT count(*) FROM chunks").fetchone()[0]
    if limit:
        ids = ids[:limit]
    if not ids:
        return {"embedded": 0, "seconds": 0.0, "chunks_per_s": 0.0, "tokens_per_s": 0.0}

    if len(ids) >= BULK_REINDEX_MIN and len(ids) > total / 2:
        print(f"  {len(ids)} of {total} rows pending: dropping HNSW, rebuilding it after the embed")
        db.drop_vector_index(pg)

    model = get_embedder(model_name)
    print(f"Embedding {len(ids)} chunks with {model_name}")
    t0 = time.perf_counter()
    done = tokens = 0
    for start in range(0, len(ids), DB_BATCH):
        batch = ids[start : start + DB_BATCH]
        rows = pg.execute(
            "SELECT id, breadcrumb, text, token_estimate FROM chunks WHERE id = ANY(%s)", (batch,)
        ).fetchall()
        # A batch is padded to its longest member, so group similar lengths.
        rows.sort(key=lambda r: len(r[1]) + len(r[2]))
        vectors = list(model.embed([embed_input(r[1], r[2]) for r in rows], batch_size=EMBED_BATCH))
        with pg.transaction(), pg.cursor() as cur:
            cur.executemany(
                "UPDATE chunks SET embedding = %s, embed_model = %s WHERE id = %s",
                [(v, model_name, r[0]) for r, v in zip(rows, vectors)],
            )
        done += len(rows)
        tokens += sum(r[3] for r in rows)
        if (start // DB_BATCH) % 20 == 19 or done == len(ids):
            el = time.perf_counter() - t0
            print(f"  {done}/{len(ids)}  {done / el:.0f} chunks/s  ~{tokens / el:.0f} tokens/s", flush=True)
    el = time.perf_counter() - t0
    return {"embedded": done, "seconds": el, "chunks_per_s": done / el, "tokens_per_s": tokens / el}


# ---------------------------------------------------------------- CLI


def run(
    include_unverified: bool = False,
    skip_embed: bool = False,
    rebuild: bool = False,
    limit: int | None = None,
    data_dir: Path = DATA_DIR,
    manifest_path: Path = MANIFEST_PATH,
    database_url: str | None = None,
) -> None:
    if include_unverified:
        print(
            "WARNING: --include-unverified is a DEV-ONLY fallback. Documents verify has not judged are\n"
            "         indexed under every firm whose candidate URL fetched them. 84 URLs are claimed by\n"
            "         more than one firm, so some hits WILL be attributed to the wrong company."
        )
    # autocommit: each transaction() block below is then a real, committed
    # transaction (not a savepoint), which is what makes the run resumable.
    pg = db.connect(database_url, autocommit=True)
    if rebuild:
        with pg.transaction():
            pg.execute("DROP TABLE IF EXISTS chunks, parents, doc_firms, documents, firms CASCADE")
    db.ensure_schema(pg)

    sq = open_manifest(manifest_path)
    t0 = time.perf_counter()
    counts = sync(pg, sq, data_dir, include_unverified)
    sq.close()
    n_rows = pg.execute("SELECT count(*) FROM chunks").fetchone()[0]
    print(f"Synced in {time.perf_counter() - t0:.1f}s: {counts}; {n_rows} chunk rows")
    if counts.get("no_chunks"):
        print(f"  {counts['no_chunks']} mapped documents have no chunk file yet (run esg_rag.chunk)")

    if not skip_embed:
        stats = embed_pending(pg, limit=limit)
        if stats["embedded"]:
            print(
                f"Embedded {stats['embedded']} chunks in {stats['seconds']:.1f}s "
                f"({stats['chunks_per_s']:.1f} chunks/s, ~{stats['tokens_per_s']:.0f} tokens/s)"
            )
    t1 = time.perf_counter()
    db.ensure_vector_index(pg)
    with pg.transaction():
        pg.execute("ANALYZE firms, documents, doc_firms, parents, chunks")
    print(f"HNSW index + ANALYZE: {time.perf_counter() - t1:.1f}s")
    pg.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--include-unverified",
        action="store_true",
        help="DEV ONLY: index documents verify has not judged, under their unverified candidate firms",
    )
    parser.add_argument("--skip-embed", action="store_true", help="load rows only")
    parser.add_argument("--rebuild", action="store_true", help="drop all index tables first")
    parser.add_argument("--limit", type=int, help="embed at most this many chunks (sampling)")
    args = parser.parse_args()
    run(args.include_unverified, args.skip_embed, args.rebuild, args.limit)


if __name__ == "__main__":
    main()
