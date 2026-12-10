"""Record types passed between pipeline stages, and the chunk file format.

    IR (parse) ──chunk──> data/chunks/<sha[:2]>/<sha>.jsonl.gz ──index──> Postgres ──search──> Hit

Chunk files are derived from the IR and can be rebuilt at any time. Firm and
year are not stored in chunks: one PDF can be claimed by several firms until
verification decides, so the index joins chunks to `doc_firms` instead.
"""

import gzip
import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Parent:
    """A section-sized span (~1,500 tokens) handed to the LLM as context."""

    parent_id: str  # f"{sha256[:16]}-p{n:04d}"
    sha256: str
    section_path: tuple[str, ...]  # ("Climate", "Emissions"); empty if no heading was found
    page_start: int  # 1-based, inclusive
    page_end: int
    text: str


@dataclass(frozen=True)
class Chunk:
    """A retrieval unit (~300–500 tokens of text, or one whole table)."""

    chunk_id: str  # f"{sha256[:16]}-{seq:05d}"
    sha256: str
    seq: int  # reading order within the document, from 0
    kind: str  # "text" | "table"
    section_path: tuple[str, ...]
    page_start: int
    page_end: int
    text: str  # body only; the index prepends "Company › FY2023 › section (p. N)"
    token_estimate: int  # len(text) / 4, good enough for sizing
    parent_id: str


@dataclass(frozen=True)
class SearchFilters:
    fiscal_years: tuple[int, ...] | None = None
    firm_ids: tuple[str, ...] | None = None
    sp_indexes: tuple[str, ...] | None = None  # SP | MD | SM | EX


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    sha256: str
    firm_id: str
    firm_name: str
    fiscal_year: int
    section_path: tuple[str, ...]
    page_start: int
    page_end: int
    kind: str
    text: str  # the matched chunk
    parent_text: str  # wider context for answer generation
    url: str  # source PDF; cite as f"{url}#page={page_start}"
    score: float  # final score (reranker if used, else fused)
    lexical_rank: int | None  # 1-based rank in the keyword list, None if absent
    dense_rank: int | None  # 1-based rank in the vector list, None if absent


def chunk_file_path(data_dir: Path, sha256: str) -> Path:
    return data_dir / "chunks" / sha256[:2] / f"{sha256}.jsonl.gz"


def write_chunk_file(path: Path, parents: list[Parent], chunks: list[Chunk]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        for record_type, records in (("parent", parents), ("chunk", chunks)):
            for r in records:
                f.write(json.dumps({"type": record_type, **asdict(r)}, ensure_ascii=False) + "\n")
    tmp.replace(path)


def read_chunk_file(path: Path) -> tuple[list[Parent], list[Chunk]]:
    parents: list[Parent] = []
    chunks: list[Chunk] = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            row["section_path"] = tuple(row["section_path"])
            if row.pop("type") == "parent":
                parents.append(Parent(**row))
            else:
                chunks.append(Chunk(**row))
    return parents, chunks
