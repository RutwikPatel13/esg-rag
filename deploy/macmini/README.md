# Home server (macmini) deploy

Live at esg.rutwik.dev through the `sites-tunnel` Cloudflare tunnel → `http://esg-rag:8000`.
Stack: `~/stacks/esg-rag/` on the macmini = this folder's `compose.yml` + `env/` (chmod 600, not in git).

- `esg-rag`: `ghcr.io/rutwikpatel13/esg-rag` (built by `.github/workflows/image.yml`, linux/amd64,
  tags `latest` + commit SHA). FastAPI + React on :8000, fastembed models baked in. Limit 1 GiB;
  measured ~690 MiB peak under search, 2.4–3.3 s per search (rerank of 30 passages in batches of 8).
- `esg-rag-db`: `pgvector/pgvector:pg17`, volume `esg-rag_esg_rag_pgdata`. ~250 MB on disk
  (27,928 chunks, 55 MB HNSW). Limit 512 MiB; ~150 MiB in use.

Both are on the external `sandbox_net`; nothing is published to the host.

## Load or refresh the index

The database is a read-only copy of the local index, loaded from a `pg_dump` snapshot:

```bash
# laptop (local DB running)
docker exec esg-rag-db-1 pg_dump -U esg -d esg -Fc --no-owner --no-acl > deploy/out/esg.dump
scp deploy/out/esg.dump macmini:stacks/esg-rag/esg.dump
# macmini: fresh volume, then restore (~50 s) and restart the app
cd ~/stacks/esg-rag && docker compose down && docker volume rm esg-rag_esg_rag_pgdata
docker compose up -d esg-rag-db
docker exec -i esg-rag-db pg_restore -U esg -d esg --no-owner --no-acl < esg.dump
docker exec esg-rag-db psql -U esg -d esg -c ANALYZE && docker compose up -d
```

## Backups

Postgres needs none beyond keeping `esg.dump` (the laptop's `deploy/out/` and the macmini copy):
it is rebuilt from that snapshot. The only state made on the server is the query + feedback
log, `app.sqlite`, in volume `esg-rag_esg_rag_data`:

```bash
docker run --rm -v esg-rag_esg_rag_data:/d -v "$PWD":/o alpine cp /d/app.sqlite /o/app-$(date +%F).sqlite
```

## Answers (optional)

Search works with no keys. For cited answers, add `ESG_RAG_LLM_ORDER=gemini,groq` plus
`GEMINI_API_KEY` / `GROQ_API_KEY` to `env/esg-rag.env`, then `docker compose up -d esg-rag`.
