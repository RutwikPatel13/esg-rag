"""Index stage tests: pure helpers without a DB, then a full sync + embed
against fixture chunk files and a fixture manifest (skipped without Postgres).
A hashed bag-of-words embedder stands in for fastembed, so no model download."""

import hashlib
import os
import re
import sqlite3
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import psycopg
import pytest
from psycopg.conninfo import make_conninfo

from esg_rag import db, index
from esg_rag.index import Mapping, breadcrumb, doc_signature, load_mappings, open_manifest
from esg_rag.manifest import connect as manifest_connect
from esg_rag.models import Chunk, Parent, chunk_file_path, write_chunk_file

TEST_URL = os.environ.get("TEST_DATABASE_URL", make_conninfo(db.DATABASE_URL, dbname="esg_test"))
SHA_A = "aa" + "1" * 62  # Acme FY2023, accepted
SHA_A24 = "ab" + "2" * 62  # Acme FY2024, accepted
SHA_B = "bb" + "3" * 62  # claimed by Beta, rejected by verify
SHA_C = "cc" + "4" * 62  # Gamma, not verified yet (candidate only)


# ---------------------------------------------------------------- fixtures shared with test_search


class FakeEmbedder:
    """Deterministic 384-d hashed bag of words: similar words -> similar vectors."""

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(db.EMBED_DIM, dtype=np.float32)
        v[0] = 1e-3  # never a zero vector (cosine undefined)
        for w in re.findall(r"[a-z0-9]+", text.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % db.EMBED_DIM] += 1
        return v / np.linalg.norm(v)

    def embed(self, texts: Iterable[str], batch_size: int = 64) -> Iterator[np.ndarray]:
        return (self._vec(t) for t in texts)

    def query_embed(self, query: str) -> Iterator[np.ndarray]:
        return iter([self._vec(query)])


def make_doc(sha: str, texts: list[str], section: tuple[str, ...] = ("Climate", "Emissions")) -> tuple[list[Parent], list[Chunk]]:
    parent = Parent(f"{sha[:16]}-p0000", sha, section, 1, len(texts), " ".join(texts))
    chunks = [
        Chunk(f"{sha[:16]}-{i:05d}", sha, i, "text", section, i + 1, i + 1, t, len(t) // 4, parent.parent_id)
        for i, t in enumerate(texts)
    ]
    return [parent], chunks


def build_fixture(tmp: Path) -> tuple[Path, Path]:
    """A manifest + chunk files covering every mapping case. Returns (data_dir, manifest)."""
    data_dir = tmp / "data"
    manifest = data_dir / "manifest.sqlite"
    conn = manifest_connect(manifest)
    conn.executemany(
        "INSERT INTO firms VALUES (?, ?, ?, ?)",
        [("000001", 2023, "Acme Power Co", "SP"), ("000001", 2024, "Acme Power Co", "SP"),
         ("000002", 2023, "Beta Oil Inc", "MD"), ("000003", 2023, "Gamma Retail", "SM")],
    )
    for sha in (SHA_A, SHA_A24, SHA_B, SHA_C):
        conn.execute("INSERT INTO documents (sha256, bytes, page_count, pdf_title) VALUES (?, 1, 9, 't')", (sha,))
    conn.executemany(
        "INSERT INTO doc_firms (sha256, firm_id, fiscal_year, url, verdict) VALUES (?, ?, ?, ?, ?)",
        [(SHA_A, "000001", 2023, "https://acme.example/2023.pdf", "accepted"),
         (SHA_A24, "000001", 2024, "https://acme.example/2024.pdf", "accepted"),
         (SHA_B, "000002", 2023, "https://beta.example/r.pdf", "rejected")],
    )
    conn.executemany(
        "INSERT INTO candidates (firm_id, fiscal_year, url, source, status, sha256, fetch_status) "
        "VALUES (?, ?, ?, 'test', 'live', ?, 'fetched')",
        [("000002", 2023, "https://beta.example/r.pdf", SHA_B),
         ("000003", 2023, "https://gamma.example/r.pdf", SHA_C)],
    )
    conn.commit()
    conn.close()

    docs = {
        SHA_A: [
            "Our Scope 3 emissions reduction target is 30% by 2030, validated by SBTi.",
            "We signed three PPAs for renewable electricity procurement in Texas.",
            "Scope 3 category 11 use of sold products dominates our footprint.",
            "Scope 3 supplier engagement covers 70% of spend.",
            "Scope 3 data quality improved through supplier surveys.",
            "Board oversight of climate risk follows TCFD recommendations.\x00",
        ],
        SHA_A24: ["In FY2024 our Scope 3 emissions fell 8% against the 2019 baseline."],
        SHA_B: ["Methane intensity of our upstream operations fell to 0.1%."],
        SHA_C: ["Our stores aim for net-zero operations by 2040."],
    }
    for sha, texts in docs.items():
        write_chunk_file(chunk_file_path(data_dir, sha), *make_doc(sha, texts))
    return data_dir, manifest


@pytest.fixture
def pg_url(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    if not db.reachable(make_conninfo(TEST_URL, dbname="postgres")):
        pytest.skip("Postgres not reachable (docker-compose up -d db)")
    db.ensure_database(TEST_URL)
    with db.connect(TEST_URL, autocommit=True) as conn:
        conn.execute("DROP TABLE IF EXISTS chunks, parents, doc_firms, documents, firms CASCADE")
    monkeypatch.setattr(index, "get_embedder", lambda model_name=index.EMBED_MODEL: FakeEmbedder())
    yield TEST_URL


# ---------------------------------------------------------------- pure helpers


def test_breadcrumb_format() -> None:
    assert breadcrumb("Acme Power Co", 2023, ("Climate", "Emissions"), 12) == "Acme Power Co › FY2023 › Climate › Emissions (p. 12)"
    assert breadcrumb("Acme", 2024, (), 3) == "Acme › FY2024 (p. 3)"
    assert breadcrumb("Acme", 2024, (" ", "Water "), 3) == "Acme › FY2024 › Water (p. 3)"


def test_pg_text_strips_nul() -> None:
    assert index.pg_text("Scope\x003") == "Scope3"


def test_doc_signature_tracks_file_and_mapping(tmp_path: Path) -> None:
    f = tmp_path / "c.jsonl.gz"
    f.write_text("x")
    firms = {("000001", 2023): ("Acme", "SP")}
    m = [Mapping("s", "000001", 2023, "u", "accepted")]
    sig = doc_signature(f, m, firms)
    assert sig == doc_signature(f, m, firms)
    assert sig != doc_signature(f, m, {("000001", 2023): ("Acme Corp", "SP")})  # renamed firm -> new breadcrumb
    assert sig != doc_signature(f, [Mapping("s", "000001", 2023, "u2", "accepted")], firms)
    f.write_text("xy")
    assert sig != doc_signature(f, m, firms)


def test_load_mappings_accepted_only_and_unverified_fallback(tmp_path: Path) -> None:
    _, manifest = build_fixture(tmp_path)
    conn = open_manifest(manifest)
    assert {m.sha256 for m in load_mappings(conn, False)} == {SHA_A, SHA_A24}
    dev = load_mappings(conn, True)
    # Gamma has no verdict yet -> included; Beta was rejected -> stays out.
    assert {m.sha256 for m in dev} == {SHA_A, SHA_A24, SHA_C}
    assert {m.source for m in dev if m.sha256 == SHA_C} == {"unverified"}


def test_open_manifest_is_read_only(tmp_path: Path) -> None:
    _, manifest = build_fixture(tmp_path)
    with pytest.raises(sqlite3.OperationalError):
        open_manifest(manifest).execute("DELETE FROM firms")


# ---------------------------------------------------------------- with Postgres


def _count(url: str, sql: str, *params: object) -> int:
    with psycopg.connect(url) as c:
        return c.execute(sql, params).fetchone()[0]


def test_index_end_to_end(tmp_path: Path, pg_url: str, capsys: pytest.CaptureFixture[str]) -> None:
    data_dir, manifest = build_fixture(tmp_path)
    run = lambda **kw: index.run(data_dir=data_dir, manifest_path=manifest, database_url=pg_url, **kw)  # noqa: E731

    run()
    assert _count(pg_url, "SELECT count(*) FROM chunks") == 7  # A (6) + A24 (1)
    assert _count(pg_url, "SELECT count(*) FROM chunks WHERE embedding IS NULL") == 0
    assert _count(pg_url, "SELECT count(DISTINCT embed_model) FROM chunks WHERE embed_model = %s", index.EMBED_MODEL) == 1
    with psycopg.connect(pg_url) as c:
        crumb = c.execute("SELECT breadcrumb FROM chunks WHERE chunk_id = %s", (f"{SHA_A[:16]}-00001",)).fetchone()[0]
    assert crumb == "Acme Power Co › FY2023 › Climate › Emissions (p. 2)"
    assert "chunks/s" in capsys.readouterr().out

    # Second run: nothing reloaded, nothing re-embedded.
    run()
    out = capsys.readouterr().out
    assert "'unchanged': 2" in out and "Embedding" not in out

    # Dev fallback: unverified Gamma comes in with a warning; rejected Beta does not.
    run(include_unverified=True)
    out = capsys.readouterr().out
    assert "DEV-ONLY" in out
    assert _count(pg_url, "SELECT count(*) FROM chunks WHERE firm_id = '000003'") == 1
    assert _count(pg_url, "SELECT count(*) FROM chunks WHERE firm_id = '000002'") == 0

    # Back to verified-only: Gamma is removed again (Postgres mirrors the sources).
    run()
    assert _count(pg_url, "SELECT count(*) FROM chunks WHERE firm_id = '000003'") == 0
    assert _count(pg_url, "SELECT count(*) FROM documents WHERE sha256 = %s", SHA_C) == 0


def test_changed_chunk_is_reembedded_alone(tmp_path: Path, pg_url: str) -> None:
    data_dir, manifest = build_fixture(tmp_path)
    index.run(data_dir=data_dir, manifest_path=manifest, database_url=pg_url)
    parents, chunks = make_doc(SHA_A, [
        "Our Scope 3 emissions reduction target is 30% by 2030, validated by SBTi.",
        "CHANGED TEXT about PPAs.",
        "Scope 3 category 11 use of sold products dominates our footprint.",
        "Scope 3 supplier engagement covers 70% of spend.",
        "Scope 3 data quality improved through supplier surveys.",
    ])  # one chunk edited, the last one removed
    write_chunk_file(chunk_file_path(data_dir, SHA_A), parents, chunks)
    index.run(data_dir=data_dir, manifest_path=manifest, database_url=pg_url, skip_embed=True)
    assert _count(pg_url, "SELECT count(*) FROM chunks WHERE sha256 = %s", SHA_A) == 5
    assert _count(pg_url, "SELECT count(*) FROM chunks WHERE embedding IS NULL") == 1


def test_model_change_triggers_reembed(tmp_path: Path, pg_url: str) -> None:
    data_dir, manifest = build_fixture(tmp_path)
    index.run(data_dir=data_dir, manifest_path=manifest, database_url=pg_url)
    with db.connect(pg_url, autocommit=True) as conn:
        assert index.embed_pending(conn, model_name=index.EMBED_MODEL)["embedded"] == 0
        assert index.embed_pending(conn, model_name="other/model")["embedded"] == 7
    assert _count(pg_url, "SELECT count(*) FROM chunks WHERE embed_model = 'other/model'") == 7


def test_ollama_embedder_adds_query_prefix_only_to_queries(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[list[str]] = []

    def fake_embed(self: index.OllamaEmbedder, texts: list[str]) -> list[np.ndarray]:
        sent.append(texts)
        return [np.zeros(db.EMBED_DIM, dtype=np.float32) for _ in texts]

    monkeypatch.setattr(index.OllamaEmbedder, "_embed", fake_embed)
    emb = index.OllamaEmbedder("snowflake-arctic-embed:33m")

    assert len(list(emb.embed(["a", "b", "c"], batch_size=2))) == 3
    next(emb.query_embed("scope 3 target"))

    assert sent[:2] == [["a", "b"], ["c"]]
    assert sent[2] == ["Represent this sentence for searching relevant passages: scope 3 target"]


# ---------------------------------------------------------------- fastembed twin of an Ollama model


def test_fastembed_twin_adds_the_query_prefix_and_never_uses_query_embed() -> None:
    import numpy as np

    from esg_rag.index import FastembedTwin, get_embedder

    class FakeModel:
        def __init__(self) -> None:
            self.calls: list[list[str]] = []

        def embed(self, texts: list[str], batch_size: int = 256):
            self.calls.append(list(texts))
            return iter(np.zeros(384, dtype=np.float32) for _ in texts)

        def query_embed(self, query: str):
            raise AssertionError("fastembed's query_embed gives different vectors than Ollama")

    model = FakeModel()
    twin = FastembedTwin("snowflake-arctic-embed:33m", model=model)
    next(iter(twin.query_embed("Scope 3 target")))
    list(twin.embed(["passage one", "passage two"]))

    assert model.calls == [
        ["Represent this sentence for searching relevant passages: Scope 3 target"],
        ["passage one", "passage two"],  # passages were indexed without the prefix
    ]
    with pytest.raises(SystemExit, match="no fastembed equivalent"):
        get_embedder("ollama/some-other-model", "fastembed")
