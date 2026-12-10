# HTTP API contract

The backend (`src/esg_rag/api.py`, FastAPI) and the frontend (`web/`, React) are
built against this file. Change it first, then both sides.

Base path `/api`. JSON uses snake_case. Errors return `{"detail": "<message>"}` with a
4xx/5xx status. In dev, Vite proxies `/api` to `http://localhost:8000`; in prod,
FastAPI serves the built frontend from `web/dist` at `/`.

## Shared shapes

```ts
type Filters = {
  fiscal_years?: number[];   // e.g. [2023]
  firm_ids?: string[];       // zero-padded GVKEY, e.g. "007620"
  sp_indexes?: ("SP" | "MD" | "SM" | "EX")[];
};

type Passage = {             // one retrieved chunk (from models.Hit)
  n: number;                 // 1-based rank in this response; answers cite it as [n]
  chunk_id: string;
  firm_id: string;
  firm_name: string;
  fiscal_year: number;
  section_path: string[];
  page_start: number;
  page_end: number;
  kind: "text" | "table";    // table text is markdown
  text: string;
  url: string;               // source PDF, already with "#page=<page_start>"
  score: number;
  lexical_rank: number | null;  // rank in the keyword list (null = not found by keywords)
  dense_rank: number | null;    // rank in the vector list (null = not found semantically)
};

type Citation = { n: number; firm_name: string; fiscal_year: number; section: string; page: number; url: string };
type Timings = Record<string, number>;   // milliseconds, e.g. {search_ms, llm_ms}
```

## Endpoints

### `GET /api/health`
`{ "ok": true, "documents": 205, "chunks": 20762, "fiscal_years": [2022, 2023], "llm_model": "qwen3:4b-instruct", "embed_model": "ollama/snowflake-arctic-embed:33m" }`.
`ok` is false (HTTP 200) when Postgres or Ollama is unreachable, with `"problems": [string]`.
With hosted LLMs configured, `llm_model` is the fallback chain in order, e.g.
`"gemini:gemini-flash-lite-latest > groq:qwen/qwen3.8-27b"`; hosted providers are not probed by health.

### `GET /api/facets`
Filter options, covering only firms and years that have indexed documents.
`{ "fiscal_years": [2022, 2023], "indexes": [{"code": "SP", "label": "S&P 500"}, …], "firms": [{"firm_id": "007620", "name": "MURPHY OIL CORP", "sp_index": "MD", "fiscal_years": [2022]}] }`

### `POST /api/search`
Request `{ "query": string, "filters"?: Filters, "k"?: number (default 10, max 30), "rerank"?: boolean (default true) }`.
Response `{ "query_id": string, "passages": Passage[], "timings": Timings }`.

### `POST /api/answer/stream` (Server-Sent Events, `text/event-stream`)
Request `{ "question": string, "filters"?: Filters, "k"?: number (default 6) }`.
Events arrive in this order (each `data:` is JSON):
1. `event: passages`: `{ "query_id": string, "passages": Passage[] }`, sent as soon as retrieval finishes (about 4 s).
2. `event: token`: `{ "text": string }`, repeated. Raw model output while it streams. The UI
   may render it live, but it is unvalidated.
3. `event: done`: `{ "grounded": boolean, "text": string, "citations": Citation[], "timings": Timings }`.
   `text` is the validated answer: invalid `[n]` removed, or the fixed refusal when
   `grounded` is false. The UI **must replace** the streamed text with it. When
   `grounded` is false the UI shows the refusal plus the passages, never the raw stream.
4. `event: error`: `{ "detail": string }`, sent instead of `done` on failure.

`POST /api/answer` returns the same `done` payload plus `query_id` and `passages`
in one JSON response (for tests and non-streaming clients).

### `POST /api/feedback`
Request `{ "query_id": string, "target": "answer" | "passage", "chunk_id"?: string (required when target is "passage"), "rating": 1 | -1, "comment"?: string (≤ 1000 chars) }`.
Response `{ "ok": true, "feedback_id": number }`. Rating the same target again overwrites the previous rating.

## Behaviour details (as implemented)
- Validation errors (422) also return a single string `detail`, not FastAPI's list.
- `POST /api/feedback` returns 404 for an unknown `query_id`, and 422 when the
  `chunk_id` was not returned for that query or an answer rating targets a search.
- `/api/health`: `documents`/`chunks` are `null` when Postgres is down.
- Answer `passages` are those that fit the LLM's context, so there may be fewer than `k`.
- `timings` may carry extra keys (`queue_ms`, `lexical_ms`, `dense_ms`, `rerank_ms`, …).
  `queue_ms` is time spent waiting for the process-wide search lock.
- `/api/facets` lists only index codes present in the index. `EX` is labelled
  "Outside the S&P 1500".
- Rate limits (only where configured, e.g. the public Space): `POST /api/search`
  and both answer routes return **429** with a string `detail` and a
  `Retry-After` header (seconds) once a limit is reached. Limits are per client
  IP (first `X-Forwarded-For` entry) for search and answers, plus one global
  cap on answers shared by all clients, whose `detail` says search still works.
  `/api/answer/stream` checks limits before streaming, so a refusal is a plain
  JSON 429, never an SSE `error` event. Windows are fixed (per minute, per UTC day).
- When the LLM chain falls back (provider 429, 5xx, timeout), `timings.llm_fallbacks`
  counts the providers that failed first. If every provider fails, the stream
  ends with `error` naming each one's failure.

## Logging (backend)
Every search and answer is written to `data/app.sqlite` with its `query_id`:
the query, filters, returned chunk ids in rank order, answer text, grounded flag,
model names and timings. Feedback rows reference `query_id`. This log is the
feedback loop's raw material: `python -m esg_rag.feedback export` turns rated
results into candidate golden-set items for human review (see `eval/README.md`).
