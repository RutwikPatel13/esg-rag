# App-only image for the home server: FastAPI + the built React app on :8000.
# Postgres runs as its own container (see compose.yml next to this file),
# unlike the Hugging Face image in deploy/Dockerfile, which bundles both.
#
#   docker build -f deploy/macmini/Dockerfile -t esg-rag .     # from the repo root

# ---- React build. Vite can't build from a path containing '#', which the
# local checkout has; /web here doesn't, and scripts/vite.mjs handles both.
FROM node:22-slim AS web
RUN corepack enable && corepack prepare pnpm@9.15.9 --activate
WORKDIR /web
# .npmrc sets node-linker=hoisted, which scripts/vite.mjs's preserve-symlinks run needs.
COPY web/package.json web/pnpm-lock.yaml web/.npmrc ./
RUN pnpm install --frozen-lockfile
COPY web/ ./
RUN pnpm build

# ---- API
FROM python:3.13-slim-bookworm
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONUNBUFFERED=1
COPY deploy/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

RUN useradd -m -u 1000 app
USER app
ENV HOME=/home/app \
    PYTHONPATH=/app/src \
    FASTEMBED_CACHE_PATH=/home/app/models \
    ESG_RAG_DATA=/home/app/data
# Query embedder (fastembed twin of the index's Ollama model) and reranker,
# baked in so a start downloads nothing.
RUN mkdir -p /home/app/data && python -c "from fastembed import TextEmbedding; from fastembed.rerank.cross_encoder import TextCrossEncoder; \
TextEmbedding('snowflake/snowflake-arctic-embed-s', cache_dir='/home/app/models'); \
TextCrossEncoder('Xenova/ms-marco-MiniLM-L-6-v2', cache_dir='/home/app/models')"

# Defaults; compose's env file overrides any of them. RERANK_TOP/CHARS are the
# values measured for 2 CPUs. Rate limits keep hosted LLMs inside free tiers.
ENV HF_HUB_OFFLINE=1 \
    ESG_RAG_EMBED_BACKEND=fastembed \
    ESG_RAG_RERANK_TOP=30 \
    ESG_RAG_RERANK_CHARS=1200 \
    ESG_RAG_RERANK_BATCH=8 \
    ESG_RAG_RATE_ANSWER_IP=4/min,30/day \
    ESG_RAG_RATE_SEARCH_IP=30/min,500/day \
    ESG_RAG_RATE_ANSWER_GLOBAL=10/min,300/day

COPY --chown=app src/esg_rag /app/src/esg_rag
COPY --chown=app --from=web /web/dist /app/web/dist
WORKDIR /app
EXPOSE 8000

# /api/health reports ok=false when no LLM is reachable, but search still
# works without one, so health here means "Postgres answers with chunks".
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
  CMD python -c "import json,urllib.request as u; b=json.load(u.urlopen('http://127.0.0.1:8000/api/health',timeout=8)); exit(0 if b.get('chunks') else 1)"

CMD ["python", "-m", "esg_rag.api", "--host", "0.0.0.0", "--port", "8000"]
