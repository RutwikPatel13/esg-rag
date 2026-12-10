# CLAUDE.md

## Project

A rebuild of the 2024 Energy Transition Initiative RA pipeline (the notebooks
in `../RP/`) as a proper RAG system: collect S&P 1500 sustainability reports,
parse them with page-level structure, and let researchers search them and get
answers with page citations. Built as a portfolio project. Scope is fiscal years
2023, 2024 and 2025, starting with FY2023.

Status for FY2023: the whole pipeline runs end to end. 674 docs parsed;
verify accepted 206; those 205 with text are indexed (20,762 chunks). Cited
answers come from a free local LLM. Retrieval on the 27 golden questions the
index can answer: recall@10 0.74 (page level), 0.87 (document level), with
rerank (`eval/results/`). Not built yet: the API/UI and the feedback loop.
Open decision: about 150 reports were rejected only because they cover 2022
data, and could be indexed as FY2022. FY2024/25 plan: constituents from SEC N-PORT,
report discovery via the Exa search API, keyed on CIK.

**Storage decision: PDFs are not kept.** `fetch` downloads each PDF, records its
SHA-256, parses it to a gzipped JSON IR, then deletes it (about 1 MB of IR per
100 MB of PDF). The IR is the source of truth for everything downstream, so a
parser change means re-downloading. Citations link to `url#page=N`.

## Stack

- Python 3.13 in `.venv` (pip + `pyproject.toml`, installed editable), pytest
- `httpx` (async) for network calls, stdlib `sqlite3` for the manifest
- PyMuPDF for parsing (AGPL, which is fine for a public portfolio repo)
- Postgres 17 + pgvector in Docker (Colima) on port 5433, via `docker-compose`
- Ollama (`brew services start ollama`, port 11434, Apple GPU):
  `snowflake-arctic-embed:33m` embeddings (384-d, ~40 chunks/s) and
  `qwen3:4b-instruct` for answers. Everything is free and local, with no API keys.
- fastembed (ONNX, CPU only): `Xenova/ms-marco-MiniLM-L-6-v2` reranker. It is
  also the CPU fallback embedder (`BAAI/bge-small-en-v1.5`, ~4 chunks/s).
- FastAPI + React (`web/`, pnpm). Hosted LLMs optional: `ESG_RAG_LLM_ORDER` (answer.py)

## Layout

```
esg-rag/
├── src/esg_rag/
│   ├── config.py     # paths; ESG_RAG_DATA moves data/ elsewhere
│   ├── manifest.py   # SQLite schema: firms, candidates, documents (+ column migrations)
│   ├── seed.py       # FY2023 universe + legacy URLs from ../RP/
│   ├── probe.py      # 1 KiB ranged GET per URL → status + file size
│   ├── fetch.py      # download → sha256 → parse (process pool) → delete PDF
│   ├── parse.py      # PDF → IR: blocks [text, size, bold] + bbox, outline, tables, metadata
│   ├── verify.py     # which firm-year each doc really belongs to → doc_firms
│   ├── chunk.py      # IR → parents + chunks (section paths, tables whole) → data/chunks/
│   ├── models.py     # shared contract: Parent, Chunk, SearchFilters, Hit, chunk-file I/O
│   ├── db.py         # Postgres schema (derived, rebuildable view)
│   ├── index.py      # SQLite + chunk files → Postgres, embeddings
│   ├── search.py     # lexical + HNSW → RRF → rerank → Hit list
│   ├── answer.py     # Hits → numbered passages → LLM → validated [n] citations
│   ├── evaluate.py   # golden-set retrieval metrics
│   └── status.py     # summary table
├── eval/             # golden_fy2023.jsonl, verify_labels.csv, results/
├── tests/
├── docker-compose.yml
└── data/             # gitignored: manifest.sqlite, parsed/, chunks/, *.log
```

## Commands

```bash
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q                      # all tests (fast, no network)
pytest -q tests/test_probe.py  # one file
python -m esg_rag.seed         # idempotent
python -m esg_rag.probe        # checks rows with status new/retry only
python -m esg_rag.fetch --limit 10   # sample; no flag = all live, unfetched URLs
python -m esg_rag.verify [--dry-run] [--eval eval/verify_labels.csv]
python -m esg_rag.chunk [--limit N] [--force]   # ~70 s for all docs
docker-compose up -d db        # `docker compose` (v2 plugin) is not installed
python -m esg_rag.index [--skip-embed] [--rebuild]   # resumable
python -m esg_rag.search "Scope 3 target" [--year 2023] [--firm ID] [--index SP] [--no-rerank]
python -m esg_rag.answer "Which utilities plan to retire coal by 2030?" [--firm ID] [-k 6]
python -m esg_rag.evaluate [--no-rerank] [--type lexical]
python -m esg_rag.status
sqlite3 -header -column data/manifest.sqlite "SELECT status, COUNT(*) FROM candidates GROUP BY status"
```

Run the relevant tests before calling a change done.

## Deploy

- Live: home server `macmini`, `~/stacks/esg-rag/` (app + pgvector containers on `sandbox_net`),
  image `ghcr.io/rutwikpatel13/esg-rag` from `.github/workflows/image.yml`. See `deploy/macmini/README.md`.

### Hugging Face Docker Space (older; the user publishes)

- `deploy/`: `Dockerfile` (Postgres 17 + pgvector + API, uid 1000, :7860), `entrypoint.sh` (fetch
  `esg.dump` from the private dataset, restore, serve), `log_sync.py` (log backup, `ESG_RAG_LOG_SYNC=1`),
  `publish.py` (real runs are the user's; `--dry-run --stage deploy/out/space` makes no network calls).
- Snapshot: `docker exec esg-rag-db-1 pg_dump -U esg -d esg -Fc --no-owner --no-acl > deploy/out/esg.dump`.
  Local test: `docker build -t esg-space deploy/out/space`, then `docker run --env-file .env -p 7860:7860
  -e ESG_RAG_SNAPSHOT=/snap/esg.dump -v "$PWD/deploy/out:/snap:ro" esg-space`.

## Data model

- `firms (firm_id, fiscal_year)`: `firm_id` is the Compustat GVKEY as a
  **zero-padded 6-char string**. `sp_index`: SP=S&P 500, MD=MidCap 400,
  SM=SmallCap 600, EX=outside the 1500.
- `candidates`: one row per (firm, year, url). Status values are
  `new | live | not_pdf | dead | blocked | retry`. `content_length` is set only
  for `live` rows. `fetch_status` is `fetched | not_pdf | fetch_failed |
  parse_failed`, and `sha256` links a row to `documents`.
- `documents`: one row per distinct PDF (by hash), with page, table, OCR and
  outline counts and the IR path relative to `DATA_DIR`.
- `doc_firms`: verify's verdict per (sha256, firm_id, fiscal_year):
  `accepted | rejected | uncertain`. Only `accepted` rows are indexed.
- IR pages hold `blocks` (bbox + `[text, font size, bold]` lines), `tables`
  (markdown, already filtered), and `need_ocr`. Table cells also appear as
  blocks, so chunking must drop blocks inside a table bbox.
- The FY2023 universe is the FY2022 constituent list
  (`../RP/List of Companies_raw(2022).csv`), as the 2024 pipeline used it.
  FY2024 and FY2025 need real constituent lists.

## Things that will bite you

- `../RP/` in this file means the 2024 notebooks folder (`Energy Transition Initiative/RP`),
  which no longer sits beside the repo. `seed` reads it via `ESG_RAG_LEGACY_DIR`.
- **Disk is nearly full** (about 13 GB free on a 460 GB drive). PDFs are never
  stored; check free space before anything that writes GBs.
- Legacy candidates are often another firm's report (84 URLs have several
  claimants). Only `doc_firms.verdict='accepted'` counts as a firm's report.
- `../RP/` notebooks contain live API keys and a third party's login. Read their
  CSVs as input only. Never copy notebook code or cells into this repo.
- `find_tables()` flags layout grids on designed pages as tables (about 90%
  false positives in the sample). `is_real_table` filters them, so tune it
  against real reports, not synthetic ones.
- Error pages are often served at `.pdf` URLs with status 200/206. Classify by
  the `%PDF` magic bytes, never by extension or Content-Type.
- The repo path contains `#`. Open SQLite URIs with `MANIFEST_PATH.as_uri()`,
  because a raw `#` truncates the URI.
- `index --include-unverified` is dev-only: it embeds wrong-company names into
  breadcrumbs (e.g. GSK under Arrowhead), so don't use it for real runs.
- 16 GB RAM, often swapping: check `sysctl vm.swapusage` before long runs.
  Colima's instance config must say `disk: 100`, or `colima start` fails.
- Parse defects that need a re-download to fix: lost ligatures (`fnancial`),
  footnote markers merged into numbers (`2025²` → `20252`), and no text on
  scanned (`need_ocr`) pages.
- Ollama must be running for index, search and answer, unless
  `ESG_RAG_EMBED_BACKEND=fastembed` (identical vectors on the CPU; the Space uses it).
  Changing `ESG_RAG_EMBED_MODEL` re-embeds every row (rows record `embed_model`).
- Plain `qwen3:4b` always reasons before answering (it ignores `/no_think` and
  `reasoning_effort`) and used the whole token budget. Use the `-instruct` build.
- Probe and fetch hit company servers. Keep `PER_HOST` low, and ask before
  running anything that makes thousands of requests or calls a paid API.

## Conventions

- One module per pipeline stage, each runnable with `python -m esg_rag.<stage>`,
  each idempotent and resumable through manifest status columns.
- Pure helpers (classification, parsing of headers or rows) are separate
  functions with unit tests. Network code stays thin.
- Type hints on every function signature.
- Comment the why, not the what.

## How I want you to work

- Ask before adding a dependency.
- Make the smallest change that solves the problem.
- If a task touches more than about three files, outline the plan first.
- Don't commit, push, or open PRs unless I ask.
