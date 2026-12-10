#!/bin/sh
# Container start: get the index snapshot, restore it into a fresh Postgres, serve on :7860.
#
# The Space's disk is wiped on every restart, so Postgres is rebuilt from the
# pg_dump snapshot each time (about a minute: most of it is rebuilding HNSW).
# Local runs can skip the download by mounting a snapshot and pointing
# ESG_RAG_SNAPSHOT at it. Never `set -x` here: HF_TOKEN is in the environment.
set -eu

PGDATA="${PGDATA:-$HOME/pgdata}"
SNAPSHOT="${ESG_RAG_SNAPSHOT:-$HOME/snapshot/esg.dump}"
export PGHOST=127.0.0.1 PGPORT=5432 PGUSER=esg
mkdir -p "$ESG_RAG_DATA"

if [ ! -s "$SNAPSHOT" ]; then
  echo "fetching index snapshot esg.dump from dataset ${ESG_RAG_INDEX_REPO}"
  python /app/deploy/hf_http.py download dataset "$ESG_RAG_INDEX_REPO" esg.dump "$SNAPSHOT"
fi

fresh=0
if [ ! -s "$PGDATA/PG_VERSION" ]; then
  initdb -D "$PGDATA" -U esg --auth=trust --encoding=UTF8 --locale=C.UTF-8 >/dev/null
  fresh=1
fi
# fsync off: this database is a disposable copy of the snapshot, rebuilt on
# every start, and only read after the restore. dynamic_shared_memory_type=mmap:
# the parallel HNSW build wants ~530 MB of shared memory, and containers get a
# 64 MB /dev/shm, so back it with files under PGDATA instead.
pg_ctl -D "$PGDATA" -l "$HOME/postgres.log" -w -t 120 start -o "-c listen_addresses=127.0.0.1 -c port=5432 \
  -c unix_socket_directories=/tmp -c shared_buffers=256MB -c maintenance_work_mem=512MB -c work_mem=32MB \
  -c dynamic_shared_memory_type=mmap -c max_wal_size=2GB -c fsync=off -c synchronous_commit=off -c full_page_writes=off"

if [ "$fresh" = 1 ]; then
  t0=$(date +%s)
  createdb esg
  # -j 2: tables load and indexes (GIN, HNSW) build in parallel on the Space's 2 vCPUs.
  pg_restore -d esg --no-owner --no-acl -j 2 "$SNAPSHOT"
  psql -d esg -qc "ANALYZE"
  echo "index restored in $(( $(date +%s) - t0 )) s: $(psql -d esg -Atc 'SELECT count(*) FROM chunks') chunks"
fi

if [ "${ESG_RAG_LOG_SYNC:-0}" = 1 ]; then
  python /app/deploy/log_sync.py restore || echo "query log restore failed; starting with an empty log"
  python /app/deploy/log_sync.py loop &
fi

exec python -m esg_rag.api --host 0.0.0.0 --port 7860
