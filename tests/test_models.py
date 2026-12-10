from pathlib import Path

from esg_rag.models import Chunk, Parent, chunk_file_path, read_chunk_file, write_chunk_file


def test_chunk_file_round_trip(tmp_path: Path) -> None:
    sha = "ab" + "0" * 62
    parent = Parent(f"{sha[:16]}-p0000", sha, ("Climate", "Emissions"), 3, 4, "Scope 1 fell 12%.")
    chunk = Chunk(f"{sha[:16]}-00000", sha, 0, "text", ("Climate", "Emissions"), 3, 3, "Scope 1 fell 12%.", 4, parent.parent_id)

    path = chunk_file_path(tmp_path, sha)
    write_chunk_file(path, [parent], [chunk])

    assert path == tmp_path / "chunks" / "ab" / f"{sha}.jsonl.gz"
    assert read_chunk_file(path) == ([parent], [chunk])
