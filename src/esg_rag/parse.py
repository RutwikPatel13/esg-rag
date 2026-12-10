"""Turn a PDF into the canonical document IR (gzipped JSON).

The PDF is deleted after parsing, so the IR has to carry everything later
stages need: per-page text blocks with geometry and font cues (for heading
detection and chunking), the PDF outline (for section breadcrumbs), tables as
markdown, and PDF metadata (for checking the report year).

Table cells also appear as ordinary blocks; chunking should drop blocks that
fall inside a table's bbox and use the table's markdown instead.
"""

import gzip
import json
from pathlib import Path
from typing import Any

import pymupdf

IR_VERSION = 1
PARSER = f"pymupdf-{pymupdf.__version__}"
BOLD_FLAG = 1 << 4
# A page with images but fewer characters than this is probably a scan.
OCR_CHAR_THRESHOLD = 50


def is_real_table(rows: list[list[str | None]]) -> bool:
    """Reject the table finder's false positives on designed report pages.

    On the 2023 sample, ~90% of detections were layout grids whose cells hold
    letter fragments ("o<br>e<br>s"). Real tables (GHG emissions, SASB
    indexes) have several rows, mostly filled cells, and whole words.
    """
    cells = [(c or "").strip() for row in rows for c in row]
    filled = [c for c in cells if c]
    words = " ".join(filled).split()
    if len(rows) < 3 or max((len(r) for r in rows), default=0) < 2 or not words:
        return False
    fill_ratio = len(filled) / len(cells)
    single_char_share = sum(len(w) == 1 for w in words) / len(words)
    mean_word_len = sum(map(len, words)) / len(words)
    return fill_ratio >= 0.5 and single_char_share < 0.3 and mean_word_len >= 3


def parse_block(block: dict[str, Any]) -> dict[str, Any] | None:
    """Reduce a PyMuPDF text block to its bbox and [text, font size, bold] lines."""
    lines = []
    for line in block.get("lines", []):
        spans = [s for s in line["spans"] if s["text"].strip()]
        if not spans:
            continue
        text = "".join(s["text"] for s in line["spans"]).strip()
        size = max(s["size"] for s in spans)
        # Many PDFs mark bold only in the font name, not in the flags.
        bold = all(s["flags"] & BOLD_FLAG or "bold" in s["font"].lower() for s in spans)
        lines.append([text, round(size, 1), bold])
    if not lines:
        return None
    return {"bbox": [round(v, 1) for v in block["bbox"]], "lines": lines}


def parse_page(page: pymupdf.Page) -> dict[str, Any]:
    raw = page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)
    blocks = [b for b in (parse_block(rb) for rb in raw["blocks"] if rb.get("type") == 0) if b]
    chars = sum(len(line[0]) for b in blocks for line in b["lines"])

    tables = []
    table_error = None
    try:
        for t in page.find_tables().tables:
            if is_real_table(t.extract()):
                tables.append({"bbox": [round(v, 1) for v in t.bbox], "markdown": t.to_markdown()})
    except Exception as e:  # the table finder raises on some malformed pages; keep the text
        table_error = f"{type(e).__name__}: {e}"[:200]

    return {
        "page": page.number + 1,
        "width": round(page.rect.width, 1),
        "height": round(page.rect.height, 1),
        "blocks": blocks,
        "tables": tables,
        "table_error": table_error,
        "need_ocr": chars < OCR_CHAR_THRESHOLD and bool(page.get_images()),
    }


def parse_pdf(path: Path, sha256: str) -> dict[str, Any]:
    with pymupdf.open(path) as doc:
        if doc.needs_pass and not doc.authenticate(""):
            raise ValueError("PDF is password-protected")
        meta = doc.metadata or {}
        return {
            "ir_version": IR_VERSION,
            "parser": PARSER,
            "sha256": sha256,
            "page_count": doc.page_count,
            "metadata": {k: meta.get(k) or None for k in ("title", "author", "subject", "creationDate", "modDate")},
            "toc": [[level, title.strip(), page] for level, title, page in doc.get_toc(simple=True)],
            "pages": [parse_page(page) for page in doc],
        }


def ir_stats(ir: dict[str, Any]) -> dict[str, Any]:
    pages = ir["pages"]
    return {
        "page_count": ir["page_count"],
        "text_chars": sum(len(line[0]) for p in pages for b in p["blocks"] for line in b["lines"]),
        "pages_need_ocr": sum(p["need_ocr"] for p in pages),
        "table_count": sum(len(p["tables"]) for p in pages),
        "toc_entries": len(ir["toc"]),
        "pdf_title": ir["metadata"]["title"],
        "pdf_created": ir["metadata"]["creationDate"],
    }


def write_ir(ir: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(ir, f, ensure_ascii=False, separators=(",", ":"))
    tmp.replace(path)  # never leave a half-written IR behind


def read_ir(path: Path) -> dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def parse_to_file(pdf_path: Path, sha256: str, ir_path: Path) -> dict[str, Any]:
    """Parse and write the IR; return the stats row. Runs in a worker process."""
    ir = parse_pdf(pdf_path, sha256)
    write_ir(ir, ir_path)
    return ir_stats(ir)
