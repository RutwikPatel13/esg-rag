---
title: ESG Report Search
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
short_description: Search and cited answers over S&P 1500 ESG reports
---

# ESG Report Search

Search the sustainability reports of S&P 1500 companies and ask questions
about their energy-transition targets, initiatives and metrics. Answers cite
the exact report pages they draw on, and every citation links to the original PDF.

**Data credit.** All passages come from public company sustainability / ESG
reports, published by the companies themselves. Nothing is rehosted: each
result links to the report on the company's own site, opened at the cited
page. The reports remain the work and property of their publishers. Coverage is
fiscal year 2023 (some FY2022 reports), and only reports matched to the right
company by an automated check are included, so some companies are missing.

**How it works.** Hybrid retrieval (Postgres full-text + pgvector HNSW,
reciprocal-rank fusion, cross-encoder rerank) over page-level chunks. Answers
come from a hosted LLM that sees only the retrieved passages and must cite
them; an answer with no valid citation is not shown. A portfolio project
that rebuilds a 2024 research-assistant pipeline from USC Marshall's Energy
Transition Initiative.

**Usage limits.** This is a free demo: answers are rate-limited per visitor
and capped per day in total. Search keeps working when the answer budget is used up.

**Privacy.** Queries and thumbs-up/down ratings are logged without IP
addresses, to evaluate and improve retrieval.

## Runtime

One container: Postgres 17 + pgvector restored at start from a `pg_dump`
snapshot kept in a private dataset, FastAPI + uvicorn serving the API and
the built React app on port 7860. The Space disk is wiped on restart. With
`ESG_RAG_LOG_SYNC=1`, `deploy/log_sync.py` backs the query and feedback log
up to the private dataset (`logs/app.sqlite`) every 30 minutes and restores
it on start.

Secrets: `HF_TOKEN` (reads the snapshot; writes the log backup if enabled),
`GEMINI_API_KEY`, `GROQ_API_KEY`. Variables: `ESG_RAG_LLM_ORDER`,
`ESG_RAG_INDEX_REPO`, plus any `ESG_RAG_*` default set in the Dockerfile.
