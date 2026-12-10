from pathlib import Path
from typing import Any

from esg_rag.chunk import (
    CHUNK_MAX_CHARS,
    Elem,
    Unit,
    assign_sections,
    body_size,
    build_parents,
    chunk_document,
    clean_table,
    clean_toc,
    dehyphenate_join,
    demote_weak_headings,
    find_running_lines,
    is_chart_debris,
    is_heading_line,
    is_page_label,
    join_lines,
    norm_key,
    order_blocks,
    page_elements,
    process,
    split_sentences,
    split_table,
    toc_usable,
    unspace,
    window_text,
)
from esg_rag.models import chunk_file_path, read_chunk_file

SHA = "ab" * 32
BODY = "Our emissions fell sharply this year because we replaced old equipment across many sites. "


def block(x0: float, y0: float, x1: float, y1: float, *lines: tuple[str, float, bool]) -> dict[str, Any]:
    return {"bbox": [x0, y0, x1, y1], "lines": [list(line) for line in lines]}


def page(n: int, blocks: list[dict[str, Any]], tables: list[dict[str, Any]] | None = None,
         need_ocr: bool = False) -> dict[str, Any]:
    return {"page": n, "width": 612.0, "height": 792.0, "blocks": blocks, "tables": tables or [],
            "table_error": None, "need_ocr": need_ocr}


def ir(pages: list[dict[str, Any]], toc: list[list[Any]] | None = None) -> dict[str, Any]:
    return {"sha256": SHA, "page_count": len(pages), "toc": toc or [], "pages": pages}


# ---------------------------------------------------------------- text helpers

def test_norm_key_ignores_digits_and_case() -> None:
    assert norm_key("2023 Sustainability Report | 14") == norm_key("2023 SUSTAINABILITY REPORT | 15")
    assert is_page_label("Page 12") and is_page_label("7") and is_page_label("3 of 40")
    assert not is_page_label("Scope 1 emissions")


def test_body_size_is_char_weighted_mode() -> None:
    pages = [page(1, [block(0, 0, 1, 1, ("Big title", 24.0, True), ("x" * 200, 9.0, False))])]
    assert body_size(pages) == 9.0


def test_heading_line_cues() -> None:
    assert is_heading_line(["Climate Strategy", 14.0, False], 10.0)  # larger
    assert is_heading_line(["Water Management", 10.0, True], 10.0)  # short bold
    assert not is_heading_line(["We cut emissions.", 14.0, True], 10.0)  # sentence
    assert not is_heading_line(["since 2013", 14.0, True], 10.0)  # wrapped caption
    assert not is_heading_line(["95% of employees", 24.0, True], 10.0)  # stat callout
    assert not is_heading_line(["12", 24.0, True], 10.0)  # page number
    assert not is_heading_line(["Plain body line", 10.0, False], 10.0)
    assert is_heading_line(["2.1 Emissions", 14.0, False], 10.0)


def test_unspace_letter_spaced_headings() -> None:
    assert unspace("E N V I R O N M E N TA L") == "ENVIRONMENTAL"
    assert unspace("A Focus on Water") == "A Focus on Water"


def test_dehyphenation_uses_document_vocabulary() -> None:
    vocab = {"sustainable", "electricity", "driven"}
    assert dehyphenate_join("our sus-", "tainable goals", vocab) == "our sustainable goals"
    assert dehyphenate_join("electricity-", "driven pumps", vocab) == "electricity-driven pumps"
    assert dehyphenate_join("Scope 1 -", "Direct", vocab) == "Scope 1 - Direct"
    assert dehyphenate_join("end of line", "next line", vocab) == "end of line next line"


def test_join_lines_keeps_bullets_apart() -> None:
    text = join_lines(["Our goals:", "•\t Cut waste", "by half", "•\t Reuse water"], set())
    assert text == "Our goals:\n• Cut waste by half\n• Reuse water"


# ---------------------------------------------------------------- cleaning

def test_running_footer_dropped_but_section_title_kept_once() -> None:
    pages = []
    for n in range(1, 9):
        title = ("Climate Action", 18.0, True) if n in (3, 4, 5) else ("Other", 9.0, False)
        pages.append(page(n, [
            block(36, 20, 300, 40, title),
            block(36, 100, 576, 700, (BODY, 9.0, False)),
            block(36, 750, 576, 770, ("ACME 2023 ESG Report", 8.0, False), (str(n), 8.0, False)),
        ]))
    drop = find_running_lines(pages, 9.0)
    assert all((n, "acme # esg report") in drop for n in range(1, 9))
    assert (3, "climate action") not in drop  # first page of the run
    assert (4, "climate action") in drop and (5, "climate action") in drop


def test_page_elements_drops_table_cells_and_chart_debris() -> None:
    table = {"bbox": [36, 300, 576, 400], "markdown": "|Year|Tons|\n|---|---|\n|2022|5|\n|2023|4|"}
    p = page(1, [
        block(36, 100, 576, 200, (BODY, 9.0, False)),
        block(40, 310, 200, 330, ("Year Tons", 9.0, True)),  # a table cell
        block(40, 500, 80, 510, ("3,500,000", 6.0, False)),  # an axis tick
    ], [table])
    elems = page_elements(p, 9.0, set(), set())
    assert [e.kind for e in elems] == ["para", "table"]
    assert is_chart_debris(block(0, 0, 1, 1, ("Onshore Offshore", 6.0, False)), 9.0)
    assert not is_chart_debris(block(0, 0, 1, 1, ("Footnote: data covers 2023 operations", 7.0, False)), 9.0)


def test_order_blocks_reads_columns_after_full_width_title() -> None:
    blocks = [
        block(312, 100, 576, 200, ("R1", 9, False)),
        block(36, 100, 300, 200, ("L1", 9, False)),
        block(36, 40, 576, 80, ("Title", 20, True)),  # stream order puts it late
        block(312, 210, 576, 300, ("R2", 9, False)),
        block(36, 210, 300, 300, ("L2", 9, False)),
        block(36, 700, 576, 720, ("Footnote", 7, False)),
    ]
    order = [b["lines"][0][0] for b in order_blocks(blocks)]
    assert order == ["Title", "L1", "L2", "R1", "R2", "Footnote"]


# ---------------------------------------------------------------- tables

def test_clean_table_collapses_merged_cells() -> None:
    md = ("|Col1|Units|2022|\n|---|---|---|\n|**GHG Emissions**|**GHG Emissions**|**GHG Emissions**|\n"
          "|||\n|Scope 1<br>total|t CO2e|1,056|")
    assert clean_table(md).splitlines() == [
        "||Units|2022|", "|---|---|---|", "|**GHG Emissions**|||", "|Scope 1 total|t CO2e|1,056|"]


def test_split_table_repeats_header() -> None:
    md = "|A|B|\n|---|---|\n" + "\n".join(f"|row {i}|{'x' * 40}|" for i in range(50))
    pieces = split_table(md, max_chars=600)
    assert len(pieces) > 1
    assert all(p.startswith("|A|B|\n|---|---|\n|row") and len(p) <= 600 for p in pieces)
    assert sum(p.count("|row ") for p in pieces) == 50


# ---------------------------------------------------------------- sections

def test_weak_headings_become_text() -> None:
    elems = [
        Elem("heading", "Climate", 1, (20.0, True)),
        Elem("para", BODY * 3, 1),
        Elem("heading", "ZERO", 1, (16.0, True)),  # stat label: its style never heads text
        Elem("para", "routine flaring", 1),
        Elem("heading", "Water", 2, (20.0, True)),
        Elem("para", BODY * 3, 2),
    ]
    out = demote_weak_headings(elems)
    assert [e.kind for e in out] == ["heading", "para", "para", "para", "heading", "para"]


def test_toc_cleaning_and_usability() -> None:
    toc = clean_toc([[1, "Slide 1", 1], [1, "Intro", 2], [1, "Climate \nAction", 3], [1, "Late", 99],
                     [1, "Report2023_P0717_en", 4]], 10)
    assert toc == [(1, "Intro", 2), (1, "Climate Action", 3)]
    assert not toc_usable(toc)
    assert toc_usable(toc + [(1, "Water", 5)])


def test_sections_from_toc_with_nested_font_headings() -> None:
    elems = [
        Elem("para", "cover", 1),
        Elem("heading", "Climate Action", 2, (20.0, False)),
        Elem("para", "a", 2),
        Elem("heading", "Methane", 2, (12.0, True)),
        Elem("para", "b", 2),
        Elem("para", "c", 3),
    ]
    toc = [(1, "Climate Action", 2), (2, "Our Targets", 3)]
    paths = [u.path for u in assign_sections(elems, toc)]
    assert paths == [(), ("Climate Action",), ("Climate Action", "Methane"), ("Climate Action", "Our Targets")]


def test_sections_from_fonts_nest_by_style() -> None:
    elems = [
        Elem("heading", "Environment", 1, (20.0, False)),
        Elem("heading", "Water", 1, (12.0, True)),
        Elem("para", "a", 1),
        Elem("heading", "Waste", 1, (12.0, True)),
        Elem("para", "b", 1),
        Elem("heading", "Social", 2, (20.0, False)),
        Elem("para", "c", 2),
    ]
    paths = [u.path for u in assign_sections(elems, [])]
    assert paths == [("Environment", "Water"), ("Environment", "Waste"), ("Social",)]


# ---------------------------------------------------------------- packing

def test_split_sentences_and_overlapping_windows() -> None:
    assert split_sentences("One fact. Two facts! • A bullet\nNext line") == ["One fact.", "Two facts!", "• A bullet", "Next line"]
    sents = [(f"Sentence number {i} says something about emissions.", 1, ()) for i in range(200)]
    windows = window_text(sents)  # type: ignore[arg-type]
    assert len(windows) > 3
    for prev, cur in zip(windows, windows[1:]):
        assert cur[0] in prev  # overlap starts from the previous window's tail
        assert sum(len(s[0]) + 1 for s in prev) <= CHUNK_MAX_CHARS + 60
    assert windows[-1][-1] == sents[-1]


def test_small_sibling_sections_share_a_parent_but_chapters_do_not() -> None:
    units = [
        Unit("text", "a" * 300, 1, ("Climate", "Leaks")),
        Unit("text", "b" * 300, 1, ("Climate", "Flaring")),
        Unit("text", "c" * 300, 2, ("Water",)),
    ]
    groups = build_parents(units)
    assert [[u.path[-1] for u in g] for g in groups] == [["Leaks", "Flaring"], ["Water"]]


# ---------------------------------------------------------------- end to end

def synthetic_ir() -> dict[str, Any]:
    pages = []
    for n in range(1, 7):
        blocks = [block(36, 750, 576, 770, ("ACME 2023 ESG Report", 8.0, False), (str(n), 8.0, False))]
        if n in (2, 4):
            blocks.append(block(36, 60, 576, 90, (["Climate", "Water"][n // 4], 20.0, True)))
        words = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot"]
        # Vary lines per page: identical lines on most pages would read as navigation chrome.
        blocks.append(block(36, 100, 576, 700, *[(f"{BODY} Site {words[n - 1]} {w}.", 10.0, False) for w in words * 2]))
        tables = []
        if n == 3:
            md = "|Scope|2023|\n|---|---|\n|Scope 1|1,056|\n|Scope 2|31|"
            tables = [{"bbox": [36, 705, 576, 745], "markdown": md}]
            blocks.append(block(40, 710, 300, 720, ("Scope 1 1,056", 10.0, False)))
        pages.append(page(n, blocks, tables))
    pages.append(page(7, [], need_ocr=True))
    return ir(pages)


def test_chunk_document_end_to_end() -> None:
    parents, chunks, stats = chunk_document(synthetic_ir())
    assert stats["sections_from"] == "fonts"
    assert [c.seq for c in chunks] == list(range(len(chunks)))
    assert all(c.chunk_id == f"{SHA[:16]}-{c.seq:05d}" for c in chunks)
    assert all(p.parent_id == f"{SHA[:16]}-p{i:04d}" for i, p in enumerate(parents))
    by_id = {p.parent_id: p for p in parents}
    for c in chunks:
        p = by_id[c.parent_id]
        assert p.page_start <= c.page_start <= c.page_end <= p.page_end
        assert c.token_estimate == len(c.text) // 4
        assert "ACME" not in c.text  # running footer removed
        assert "Scope 1 1,056" not in c.text or c.kind == "table"  # table cell blocks dropped
    tables = [c for c in chunks if c.kind == "table"]
    assert len(tables) == 1 and tables[0].section_path == ("Climate",) and "|Scope 1|1,056|" in tables[0].text
    assert {c.section_path for c in chunks} >= {(), ("Climate",), ("Water",)}
    assert all(c.page_end <= 6 for c in chunks)
    assert all(len(c.text) <= 2200 for c in chunks if c.kind == "text")


def test_process_writes_file_and_skips_empty_docs(tmp_path: Path) -> None:
    import gzip
    import json

    ir_path = tmp_path / "ir.json.gz"
    with gzip.open(ir_path, "wt") as f:
        json.dump(synthetic_ir(), f)
    out = chunk_file_path(tmp_path, SHA)
    result = process(SHA, ir_path, out)
    parents, chunks = read_chunk_file(out)
    assert result["parents"] == len(parents) and result["text"] + result["table"] == len(chunks)

    with gzip.open(ir_path, "wt") as f:
        json.dump(ir([page(1, [], need_ocr=True)]), f)
    empty_out = tmp_path / "none.jsonl.gz"
    assert "no extractable text" in process(SHA, ir_path, empty_out)["skipped"]
    assert not empty_out.exists()
