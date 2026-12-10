from pathlib import Path

import pymupdf

from esg_rag.fetch import looks_like_pdf
from esg_rag.parse import ir_stats, is_real_table, parse_pdf, read_ir, write_ir


def make_report(path: Path) -> None:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 80), "Climate Strategy", fontsize=20, fontname="hebo")
    page.insert_text((72, 120), "We aim to reach net zero Scope 1 and 2 emissions by 2040.", fontsize=10)
    doc.new_page().insert_text((72, 80), "Appendix", fontsize=10)
    doc.set_toc([[1, "Climate Strategy", 1], [1, "Appendix", 2]])
    doc.set_metadata({"title": "2023 Sustainability Report", "creationDate": "D:20240415000000"})
    doc.save(path)


def test_parse_captures_text_font_cues_toc_and_metadata(tmp_path: Path) -> None:
    pdf = tmp_path / "report.pdf"
    make_report(pdf)

    ir = parse_pdf(pdf, "abc123")

    assert ir["page_count"] == 2
    assert ir["toc"] == [[1, "Climate Strategy", 1], [1, "Appendix", 2]]
    assert ir["metadata"]["title"] == "2023 Sustainability Report"
    lines = [line for b in ir["pages"][0]["blocks"] for line in b["lines"]]
    heading = next(line for line in lines if line[0] == "Climate Strategy")
    body = next(line for line in lines if "net zero" in line[0])
    assert heading[2] is True and body[2] is False  # bold flag
    assert heading[1] > body[1]  # font size
    assert ir["pages"][0]["need_ocr"] is False


def test_ir_round_trips_and_stats(tmp_path: Path) -> None:
    pdf = tmp_path / "report.pdf"
    make_report(pdf)
    ir = parse_pdf(pdf, "abc123")

    out = tmp_path / "parsed" / "ab" / "abc123.json.gz"
    write_ir(ir, out)

    assert read_ir(out) == ir
    stats = ir_stats(ir)
    assert stats["page_count"] == 2
    assert stats["toc_entries"] == 2
    assert stats["text_chars"] > 50


def test_looks_like_pdf(tmp_path: Path) -> None:
    pdf = tmp_path / "a.pdf"
    make_report(pdf)
    html = tmp_path / "b.pdf"
    html.write_text("<!DOCTYPE html><title>Page not found</title>")
    assert looks_like_pdf(pdf)
    assert not looks_like_pdf(html)


def test_is_real_table_keeps_metric_tables() -> None:
    ghg = [
        ["GHG Emissions", "2021", "2022"],
        ["Scope 1 Metric Ton CO2e", "925,239", "1,056,513"],
        ["Scope 2 Metric Ton CO2e", "42,028", "31,707"],
    ]
    assert is_real_table(ghg)


def test_is_real_table_rejects_layout_fragments() -> None:
    assert not is_real_table([["o\ne\ns", "i"], ["s\nu", "n"], ["b", "l"]])  # letter fragments
    assert not is_real_table([["About us", "Strategy"]])  # header only
    assert not is_real_table([["Total", None, None], [None, None, None], [None, "x", None]])  # mostly empty
