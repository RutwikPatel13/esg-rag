# Hugging Face Docker Space: Postgres 17 + pgvector and the esg-rag API in one container.
#
# The build context is the Space repo, which deploy/publish.py fills with this
# file as ./Dockerfile plus src/esg_rag/, web/dist/ and deploy/. To build the
# same tree locally: python deploy/publish.py --dry-run --stage deploy/out/space
# then docker build deploy/out/space.
FROM python:3.13-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONUNBUFFERED=1

# Postgres 17 + pgvector from the PGDG apt repo (bookworm itself ships 15).
# create_main_cluster=false: the entrypoint runs initdb as uid 1000 at start.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl gnupg postgresql-common tini \
 && echo "create_main_cluster = false" >> /etc/postgresql-common/createcluster.conf \
 && install -d /usr/share/postgresql-common/pgdg \
 && curl -fsSL -o /usr/share/postgresql-common/pgdg/apt.postgresql.org.asc https://www.postgresql.org/media/keys/ACCC4CF8.asc \
 && echo "deb [signed-by=/usr/share/postgresql-common/pgdg/apt.postgresql.org.asc] https://apt.postgresql.org/pub/repos/apt bookworm-pgdg main" \
      > /etc/apt/sources.list.d/pgdg.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends postgresql-17 postgresql-17-pgvector \
 && apt-get purge -y gnupg && apt-get autoremove -y && rm -rf /var/lib/apt/lists/*

COPY deploy/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

# Spaces run the container as uid 1000; Postgres also refuses to run as root.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/usr/lib/postgresql/17/bin:$PATH \
    PYTHONPATH=/app/src \
    FASTEMBED_CACHE_PATH=/home/user/models

# Query embedder (same vectors as the index's Ollama model) and reranker,
# baked in so a cold start downloads nothing but the index snapshot.
RUN python -c "from fastembed import TextEmbedding; from fastembed.rerank.cross_encoder import TextCrossEncoder; \
TextEmbedding('snowflake/snowflake-arctic-embed-s', cache_dir='/home/user/models'); \
TextCrossEncoder('Xenova/ms-marco-MiniLM-L-6-v2', cache_dir='/home/user/models')"

# Space defaults; any of them can be overridden with a Space variable.
#   RERANK_TOP/CHARS: measured for 2 vCPUs (see CLAUDE.md, Deploy).
#   Rate limits: 10 answers/min and 300/day across all users keeps the hosted
#   LLMs inside their free tiers (Groq alone allows ~80 answers/day by tokens).
ENV HF_HUB_OFFLINE=1 \
    ESG_RAG_DATA=/home/user/data \
    DATABASE_URL=postgresql://esg@127.0.0.1:5432/esg \
    ESG_RAG_EMBED_BACKEND=fastembed \
    ESG_RAG_LLM_ORDER=gemini,groq \
    ESG_RAG_RERANK_TOP=30 \
    ESG_RAG_RERANK_CHARS=1200 \
    ESG_RAG_RATE_ANSWER_IP=4/min,30/day \
    ESG_RAG_RATE_SEARCH_IP=30/min,500/day \
    ESG_RAG_RATE_ANSWER_GLOBAL=10/min,300/day \
    ESG_RAG_INDEX_REPO=Rutwik45/esg-rag-index \
    ESG_RAG_LOG_SYNC=0

COPY --chown=user src/esg_rag /app/src/esg_rag
COPY --chown=user web/dist /app/web/dist
COPY --chown=user deploy/entrypoint.sh deploy/hf_http.py deploy/log_sync.py /app/deploy/
WORKDIR /app

EXPOSE 7860
# -g: SIGTERM reaches the whole process group, so log_sync.py gets its final backup in.
ENTRYPOINT ["tini", "-g", "--", "sh", "/app/deploy/entrypoint.sh"]
