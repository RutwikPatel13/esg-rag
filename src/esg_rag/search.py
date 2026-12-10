"""Hybrid search: Postgres full-text + HNSW dense retrieval, RRF fusion, cross-encoder rerank.

    python -m esg_rag.search "Scope 3 emissions reduction target"
    python -m esg_rag.search "net zero by 2050" --year 2023 --index SP --no-rerank -k 5
    python -m esg_rag.search "methane intensity" --firm 001234 --firm 005678

    from esg_rag.search import search
    from esg_rag.models import SearchFilters
    hits = search("SBTi validated targets", SearchFilters(fiscal_years=(2023,)), k=10)

Pipeline: the lexical and dense retrievers each return LEX_CANDIDATES /
DENSE_CANDIDATES chunk rows under the *same* filter clause; reciprocal rank
fusion (k=60) merges them; the cross-encoder rescores the top RERANK_TOP; at
most MAX_PER_DOC chunks per document are kept so one long report cannot fill
the page. Models and the DB connection are created once per process.

Lexical ranking is not BM25. ts_rank_cd scores cover density (how close and
how often query terms co-occur, weighted A for breadcrumb and B for body)
with no IDF, so a rare term like "SBTi" counts no more than "emissions". To
compensate, results are tiered: chunks containing the exact phrase first,
then chunks containing every term, then (only when those are fewer than
LEX_CANDIDATES) chunks containing any term. The dense side and the reranker
recover what this misses. See db.TS_CONFIG for the text-search config choice.

Env: DATABASE_URL, ESG_RAG_EMBED_MODEL, ESG_RAG_RERANK_MODEL (default
Xenova/ms-marco-MiniLM-L-6-v2), ESG_RAG_EF_SEARCH (default 200),
ESG_RAG_MAX_PER_DOC (default 3), ESG_RAG_RERANK_TOP (default 50),
ESG_RAG_RERANK_CHARS (default 0 = whole passage; otherwise the cross-encoder
sees only the first N characters of breadcrumb + text, for small CPUs).
"""

import argparse
import os
import time
from collections.abc import Callable, Hashable, Iterable, Sequence
from functools import lru_cache
from typing import TYPE_CHECKING, Any, TypeVar

import psycopg

from esg_rag import db
from esg_rag.index import EMBED_MODEL, MODEL_CACHE, embed_input, get_embedder
from esg_rag.models import Hit, SearchFilters

if TYPE_CHECKING:
    from fastembed.rerank.cross_encoder import TextCrossEncoder

RERANK_MODEL = os.environ.get("ESG_RAG_RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
LEX_CANDIDATES = 100
DENSE_CANDIDATES = 100
RRF_K = 60
RERANK_TOP = int(os.environ.get("ESG_RAG_RERANK_TOP", "50"))  # cross-encoder cost is linear in this
# The median passage (breadcrumb + text) is ~1,950 characters, close to the
# cross-encoder's 512-token limit; cost grows with length, so a 2-vCPU host
# can trade the passage tail for latency. 0 keeps the whole passage.
RERANK_CHARS = int(os.environ.get("ESG_RAG_RERANK_CHARS", "0"))
# One ONNX batch of RERANK_TOP 512-token passages peaks at ~1 GB on a CPU host
# (onnxruntime's arena keeps the peak); batches of 8 use ~200 MB less and run no slower.
RERANK_BATCH = int(os.environ.get("ESG_RAG_RERANK_BATCH", "64"))
MAX_PER_DOC = int(os.environ.get("ESG_RAG_MAX_PER_DOC", "3"))
# Must be >= DENSE_CANDIDATES or HNSW returns fewer rows than asked; 2x gives
# recall headroom at a cost of a few ms on a corpus this size.
EF_SEARCH = int(os.environ.get("ESG_RAG_EF_SEARCH", "200"))

K = TypeVar("K", bound=Hashable)
T = TypeVar("T")

# Filled by search(); the CLI prints it, and it is handy when tuning.
LAST_TIMINGS: dict[str, float] = {}


# ---------------------------------------------------------------- pure helpers


def filter_clause(filters: SearchFilters | None, alias: str = "c") -> tuple[str, dict[str, Any]]:
    """SQL ' AND ...' fragment + named params. Both retrievers use this one
    function, so lexical and dense candidates are always drawn from the same rows."""
    if filters is None:
        return "", {}
    sql, params = [], {}
    for column, values in (
        ("fiscal_year", filters.fiscal_years),
        ("firm_id", filters.firm_ids),
        ("sp_index", filters.sp_indexes),
    ):
        if values:  # None and () both mean "no filter"
            sql.append(f" AND {alias}.{column} = ANY(%(f_{column})s)")
            params[f"f_{column}"] = list(values)
    return "".join(sql), params


def _quote(lexeme: str) -> str:
    return "'" + lexeme.replace("\\", "\\\\").replace("'", "''") + "'"


def _variants(lexeme: str) -> list[str]:
    # Porter leaves acronym plurals alone ("PPAs" -> 'ppas', "PPA" -> 'ppa'),
    # so match both forms. A variant that never occurs in the index costs nothing.
    # The length guard keeps "gas" from also matching 'ga' (Georgia).
    if lexeme.endswith("s") and len(lexeme) >= 4:
        return [lexeme, lexeme[:-1]]
    if lexeme[-1:].isalpha():
        return [lexeme, lexeme + "s"]
    return [lexeme]


def build_tsqueries(lexemes: Iterable[str]) -> tuple[str, str | None, str] | None:
    """(all terms, all but one term, any term) in tsquery syntax, from lexemes
    that Postgres already normalised with the index's text-search config.

    The middle tier exists for latency as much as relevance: with 3+ terms it
    is still selective in the GIN index, whereas ranking every any-term match
    of a 5-word query means scoring a large share of the corpus. It is None
    when it would equal one of the other two.

    Hyphenated compounds ('net-zero') are left out of the required terms
    because their parts ('net', 'zero') are always present too; requiring the
    compound would miss chunks that write "net zero".
    """
    lex = sorted(set(lexemes))
    if not lex:
        return None
    groups = ["(" + " | ".join(_quote(v) for v in _variants(x)) + ")" for x in lex if "-" not in x]
    if not groups:
        groups = [_quote(x) for x in lex]
    all_terms = " & ".join(groups)
    most_terms = None
    if len(groups) >= 3:
        most_terms = " | ".join(
            "(" + " & ".join(g for j, g in enumerate(groups) if j != i) + ")" for i in range(len(groups))
        )
    any_term = " | ".join(_quote(v) for x in lex for v in _variants(x))
    return all_terms, most_terms, any_term


def rrf(ranked_lists: Sequence[Sequence[K]], k: int = RRF_K) -> list[tuple[K, float]]:
    """Reciprocal rank fusion: score(d) = sum over lists of 1 / (k + rank)."""
    scores: dict[K, float] = {}
    for ranked in ranked_lists:
        for rank, key in enumerate(ranked, 1):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    # Ties broken by first appearance, so the order is deterministic.
    return sorted(scores.items(), key=lambda kv: -kv[1])


def dedupe(items: Iterable[T], key: Callable[[T], Hashable]) -> list[T]:
    seen: set[Hashable] = set()
    out = []
    for item in items:
        if key(item) not in seen:
            seen.add(key(item))
            out.append(item)
    return out


def cap_per_group(items: Iterable[T], key: Callable[[T], Hashable], cap: int) -> list[T]:
    """Keep at most `cap` items per key, preserving order."""
    counts: dict[Hashable, int] = {}
    out = []
    for item in items:
        g = key(item)
        if counts.get(g, 0) < cap:
            counts[g] = counts.get(g, 0) + 1
            out.append(item)
    return out


def rerank_input(crumb: str, text: str, max_chars: int | None = None) -> str:
    s = embed_input(crumb, text)
    n = RERANK_CHARS if max_chars is None else max_chars
    return s[:n] if n > 0 else s


# ---------------------------------------------------------------- per-process resources


_conn: psycopg.Connection | None = None


def get_conn() -> psycopg.Connection:
    global _conn
    if _conn is None or _conn.closed or _conn.broken:
        _conn = db.connect(autocommit=True)
        _conn.execute(f"SET hnsw.ef_search = {EF_SEARCH}")
        # pgvector >= 0.8: with a selective filter, keep walking the graph
        # until LIMIT rows pass it, instead of returning a short list.
        _conn.execute("SET hnsw.iterative_scan = relaxed_order")
    return _conn


@lru_cache(maxsize=None)
def get_reranker(model_name: str = RERANK_MODEL) -> "TextCrossEncoder":
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(model_name, cache_dir=MODEL_CACHE)


# ---------------------------------------------------------------- retrievers


def lexical_ids(conn: psycopg.Connection, query: str, filters: SearchFilters | None, n: int = LEX_CANDIDATES) -> list[int]:
    lexemes = [r[0] for r in conn.execute(f"SELECT lexeme FROM unnest(to_tsvector('{db.TS_CONFIG}', %s))", (query,))]
    queries = build_tsqueries(lexemes)
    if queries is None:
        return []  # only stop words
    all_terms, most_terms, any_term = queries
    where, fparams = filter_clause(filters)
    sql = f"""
        SELECT c.id
        FROM chunks c
        WHERE c.tsv @@ %(match)s::tsquery {where}
        ORDER BY c.tsv @@ phraseto_tsquery('{db.TS_CONFIG}', %(q)s) DESC,
                 c.tsv @@ %(all)s::tsquery DESC,
                 c.tsv @@ %(most)s::tsquery DESC,
                 CASE WHEN c.tsv @@ %(all)s::tsquery THEN ts_rank_cd(c.tsv, %(all)s::tsquery, 1)
                      ELSE ts_rank_cd(c.tsv, %(any)s::tsquery, 1) END DESC,
                 c.id
        LIMIT %(n)s
    """
    params = {"q": query, "all": all_terms, "most": most_terms or all_terms, "any": any_term, "n": n, **fparams}
    # Widen one tier at a time and stop once a tier fills the list. Scoring
    # every match is the expensive part (no IDF, no top-k pruning in GIN), so
    # the broad any-term tier runs only when the narrower ones fall short.
    ids: list[int] = []
    for match in dict.fromkeys(t for t in (all_terms, most_terms, any_term) if t):
        ids = [r[0] for r in conn.execute(sql, {**params, "match": match})]
        if len(ids) >= n:
            break
    return ids


def dense_ids(conn: psycopg.Connection, query: str, filters: SearchFilters | None, n: int = DENSE_CANDIDATES) -> list[int]:
    # query_embed adds the model's "Represent this sentence for searching
    # relevant passages:" instruction; chunks were embedded as passages without it.
    qvec = next(iter(get_embedder(EMBED_MODEL).query_embed(query)))
    where, fparams = filter_clause(filters)
    # relaxed_order can return rows slightly out of order; re-sort the
    # materialised candidates by exact distance.
    sql = f"""
        WITH r AS MATERIALIZED (
            SELECT c.id, c.embedding <=> %(qvec)s AS d
            FROM chunks c
            WHERE c.embed_model = %(model)s {where}
            ORDER BY d
            LIMIT %(n)s
        )
        SELECT id FROM r ORDER BY d
    """
    return [r[0] for r in conn.execute(sql, {"qvec": qvec, "model": EMBED_MODEL, "n": n, **fparams})]


# ---------------------------------------------------------------- search


_DETAIL_SQL = """
    SELECT c.id, c.chunk_id, c.sha256, c.firm_id, f.name, c.fiscal_year, c.section_path,
           c.page_start, c.page_end, c.kind, c.text, c.breadcrumb, c.parent_id, df.url
    FROM chunks c
    JOIN firms f USING (firm_id, fiscal_year)
    JOIN doc_firms df USING (sha256, firm_id, fiscal_year)
    WHERE c.id = ANY(%s)
"""


def search(query: str, filters: SearchFilters | None = None, k: int = 10, rerank: bool = True) -> list[Hit]:
    conn = get_conn()
    LAST_TIMINGS.clear()
    t = time.perf_counter()

    lex = lexical_ids(conn, query, filters)
    LAST_TIMINGS["lexical_ms"] = (time.perf_counter() - t) * 1000
    t = time.perf_counter()
    dense = dense_ids(conn, query, filters)
    LAST_TIMINGS["dense_ms"] = (time.perf_counter() - t) * 1000

    t = time.perf_counter()
    fused = rrf([lex, dense])
    lex_rank = {i: r for r, i in enumerate(lex, 1)}
    dense_rank = {i: r for r, i in enumerate(dense, 1)}
    rows = {r[0]: r for r in conn.execute(_DETAIL_SQL, ([i for i, _ in fused],))}
    # (row, score). One chunk can be stored under several firm-years (db.py);
    # it is still one passage, so keep only its best-ranked copy.
    cands = dedupe(((rows[i], s) for i, s in fused if i in rows), key=lambda rs: rs[0][1])
    LAST_TIMINGS["fuse_ms"] = (time.perf_counter() - t) * 1000

    if rerank and cands:
        t = time.perf_counter()
        cands = cands[:RERANK_TOP]
        scores = get_reranker(RERANK_MODEL).rerank(query, [rerank_input(r[11], r[10]) for r, _ in cands], batch_size=RERANK_BATCH)
        cands = sorted(((r, float(s)) for (r, _), s in zip(cands, scores)), key=lambda rs: -rs[1])
        LAST_TIMINGS["rerank_ms"] = (time.perf_counter() - t) * 1000

    top = cap_per_group(cands, key=lambda rs: rs[0][2], cap=MAX_PER_DOC)[:k]
    parents = dict(conn.execute("SELECT parent_id, text FROM parents WHERE parent_id = ANY(%s)", ([r[12] for r, _ in top],)).fetchall())
    return [
        Hit(
            chunk_id=r[1],
            sha256=r[2],
            firm_id=r[3],
            firm_name=r[4],
            fiscal_year=r[5],
            section_path=tuple(r[6]),
            page_start=r[7],
            page_end=r[8],
            kind=r[9],
            text=r[10],
            parent_text=parents.get(r[12], ""),
            url=r[13],
            score=score,
            lexical_rank=lex_rank.get(r[0]),
            dense_rank=dense_rank.get(r[0]),
        )
        for r, score in top
    ]


def format_hit(n: int, h: Hit, width: int = 300) -> str:
    pages = f"p. {h.page_start}" if h.page_start == h.page_end else f"pp. {h.page_start}-{h.page_end}"
    where = " › ".join([h.firm_name, f"FY{h.fiscal_year}", *h.section_path])
    ranks = f"lex #{h.lexical_rank or '-'}, dense #{h.dense_rank or '-'}"
    snippet = " ".join(h.text.split())[:width]
    return f"{n:>2}. [{h.score:.3f}] {where}  ({pages}, {h.kind}; {ranks})\n    {h.url}#page={h.page_start}\n    {snippet}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("query")
    parser.add_argument("--year", type=int, action="append", help="fiscal year; repeatable")
    parser.add_argument("--firm", action="append", help="firm_id (GVKEY, 6 chars); repeatable")
    parser.add_argument("--index", action="append", choices=["SP", "MD", "SM", "EX"], help="repeatable")
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("-k", type=int, default=10)
    args = parser.parse_args()

    filters = SearchFilters(
        fiscal_years=tuple(args.year) if args.year else None,
        firm_ids=tuple(f.zfill(6) for f in args.firm) if args.firm else None,
        sp_indexes=tuple(args.index) if args.index else None,
    )
    # Load models before timing so the latency shown is per query, not cold start.
    get_conn()
    get_embedder(EMBED_MODEL)
    if not args.no_rerank:
        get_reranker(RERANK_MODEL)
    t = time.perf_counter()
    hits = search(args.query, filters, k=args.k, rerank=not args.no_rerank)
    ms = (time.perf_counter() - t) * 1000
    for n, h in enumerate(hits, 1):
        print(format_hit(n, h))
    breakdown = ", ".join(f"{k[:-3]} {v:.0f}" for k, v in LAST_TIMINGS.items())
    print(f"\n{len(hits)} hits in {ms:.0f} ms ({breakdown} ms)")


if __name__ == "__main__":
    main()
