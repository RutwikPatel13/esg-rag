"""Turn each parsed IR into section-aware parents and retrieval chunks.

    python -m esg_rag.chunk              # every parsed document without a chunk file
    python -m esg_rag.chunk --limit 20   # a sample
    python -m esg_rag.chunk --force      # rebuild existing chunk files too

Output: data/chunks/<sha[:2]>/<sha>.jsonl.gz (see models.py). Reads the
`documents` table read-only; resumable because a document with a chunk file is
skipped. Documents with no usable text (all pages need OCR) get no file, so a
later run picks them up once they are OCR'd.

Per document:
1. Clean: drop OCR pages, blocks inside a table bbox, running headers/footers
   (lines repeating in the top/bottom band after digit normalization) and chart
   debris (axis ticks, legends); restore reading order on multi-column pages;
   de-hyphenate and join lines into paragraphs.
2. Sections: the PDF outline when it looks real, with font-detected headings
   nested below it; otherwise font-detected headings alone.
3. Parents: up to ~1,500 tokens within one section. Chunks: ~300-500 tokens with
   ~12% sentence-aligned overlap, never crossing a parent; each table is its own
   chunk (split by rows, header repeated, above ~2,000 tokens).
"""

import argparse
import math
import re
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from esg_rag.config import DATA_DIR, MANIFEST_PATH
from esg_rag.models import Chunk, Parent, chunk_file_path, write_chunk_file
from esg_rag.parse import read_ir

WORKERS = 6
CHARS_PER_TOKEN = 4
CHUNK_MAX_CHARS = 500 * CHARS_PER_TOKEN
CHUNK_OVERLAP_CHARS = 60 * CHARS_PER_TOKEN  # ~12% of a full chunk
# A short tail is folded into the previous chunk rather than left as a stub.
CHUNK_TAIL_MERGE_CHARS = 550 * CHARS_PER_TOKEN
PARENT_MAX_CHARS = 1500 * CHARS_PER_TOKEN
TABLE_MAX_CHARS = 2000 * CHARS_PER_TOKEN
# Running headers/footers live in these fractions of the page height.
BAND = 0.12
MAX_PATH_DEPTH = 4
MIN_TEXT_CHARS = 40
SMALL_SECTION_CHARS = 300 * CHARS_PER_TOKEN
MAX_HEADING_CHARS = 120

Line = list[Any]  # [text, font size, bold], as stored in the IR
Sent = tuple[str, int, tuple[str, ...]]  # sentence text, page, section path


@dataclass
class Elem:
    """One item in reading order: a heading, a paragraph, or a table."""

    kind: str  # heading | para | table
    text: str
    page: int
    style: tuple[float, bool] = (0.0, False)  # heading font (size bucket, bold)


@dataclass
class Unit:
    """A paragraph or table assigned to a section, the input to packing."""

    kind: str  # text | table
    text: str
    page: int
    path: tuple[str, ...] = field(default_factory=tuple)


# ---------------------------------------------------------------- text helpers

def norm_key(text: str) -> str:
    """Key for spotting running lines: case-folded, digit runs collapsed to '#'."""
    t = re.sub(r"\d+", "#", text.lower())
    return re.sub(r"\s+", " ", t).strip(" .|-–—•\t")


def norm_title(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def size_bucket(size: float) -> float:
    return round(size * 2) / 2


def body_size(pages: list[dict[str, Any]]) -> float:
    """Character-weighted mode of line font sizes: the document's body text size."""
    weights: Counter[float] = Counter()
    for p in pages:
        for b in p["blocks"]:
            for text, size, _ in b["lines"]:
                weights[size_bucket(size)] += len(text)
    return weights.most_common(1)[0][0] if weights else 10.0


def is_page_label(text: str) -> bool:
    return bool(re.fullmatch(r"(page|p\.?)?\s*[#ivxlc]+(\s*(of|/)\s*#)?", norm_key(text)))


def is_heading_line(line: Line, body: float) -> bool:
    """Font cue for a heading: noticeably larger than body, or short bold text."""
    text, size, bold = line
    text = text.strip()
    letters = sum(c.isalpha() for c in text)
    if letters < 3 or len(text) > MAX_HEADING_CHARS or is_page_label(text):
        return False
    # Lowercase starts are wrapped body lines or infographic captions ("since 2013").
    if text[0] in "•●▪■◦-–*" or text[0].islower() or re.match(r"^\(?\d+[.)]?\s*$", text):
        return False
    # Stat callouts ("95% of employees", "$9.9B", ">500 MW") are set large but
    # head nothing; section numbers ("2.1 Climate") and years ("2023 Highlights") do.
    first = text.split()[0]
    numbered = re.fullmatch(r"\(?(\d+(\.\d+)+\.?|\d+[.)]|[A-Z]\d+[.)]?|(19|20)\d\d)\)?:?", first)
    if re.search(r"\d", first) and not (numbered or (first.isdigit() and int(first) <= 20)):
        return False
    larger = size >= body * 1.15 and size - body >= 1.0
    short_bold = bold and size >= body - 0.5 and len(text) <= 80
    # A sentence-final period means body copy (or a pull quote), not a title.
    return (larger or short_bold) and not text.endswith((".", ",", ";"))


def unspace(text: str) -> str:
    """Undo letter-spaced display type: "E N V I R O N M E N TA L" -> "ENVIRONMENTAL"."""
    tokens = text.split()
    if len(tokens) >= 4 and sum(len(t) == 1 for t in tokens) >= 0.6 * len(tokens):
        return "".join(tokens)
    return text


def dehyphenate_join(left: str, right: str, vocab: set[str]) -> str:
    """Join two lines, undoing a line-end hyphen when it was only typesetting.

    The document's own vocabulary decides: "sus-/tainable" joins because
    "sustainable" occurs elsewhere; "electricity-/driven" keeps its hyphen
    because "electricity" is a word on its own.
    """
    m = re.search(r"([A-Za-z]+)[-­‐]$", left)
    if not m or not right[:1].islower():
        return f"{left} {right}"
    head = m.group(1).lower()
    tail = re.match(r"[a-z]+", right)
    joined = head + (tail.group(0) if tail else "")
    if joined in vocab or head not in vocab:
        return left[:-1] + right
    return left + right


def join_lines(lines: list[str], vocab: set[str]) -> str:
    """Join a block's lines into paragraph text; bullets start a new line."""
    out = ""
    for raw in lines:
        line = re.sub(r"\s+", " ", raw.replace("­", "-")).strip()
        if not line:
            continue
        if not out:
            out = line
        elif line[0] in "•●▪■◦":
            out += "\n" + line
        else:
            out = dehyphenate_join(out, line, vocab)
    return out


def doc_vocab(pages: list[dict[str, Any]]) -> set[str]:
    words: set[str] = set()
    for p in pages:
        for b in p["blocks"]:
            for text, _, _ in b["lines"]:
                # Skip the word right before a line-end hyphen: it is a fragment.
                words.update(w.lower() for w in re.findall(r"[A-Za-z]+(?![-­‐]$)", text))
    return words


# ---------------------------------------------------------------- page cleaning

def in_band(bbox: list[float], height: float) -> bool:
    return bbox[3] <= height * BAND or bbox[1] >= height * (1 - BAND)


def find_running_lines(pages: list[dict[str, Any]], body: float) -> set[tuple[int, str]]:
    """(page, key) pairs to drop: running headers, footers and navigation.

    A key is running when it shows up in the top/bottom band on at least 3
    pages (and 10% of pages), or anywhere on 40% of pages (side menus and tab
    bars repeat in the margins of every page). Heading-sized band text that runs
    for part of the document (a section title on top of each of its pages)
    survives on the first page of each run, so section detection sees it once.
    """
    band_pages: dict[str, list[int]] = defaultdict(list)
    any_pages: dict[str, set[int]] = defaultdict(set)
    styled: dict[str, bool] = {}
    for p in pages:
        keys = set()
        for b in p["blocks"]:
            banded = in_band(b["bbox"], p["height"])
            for line in b["lines"]:
                k = norm_key(line[0])
                if not k:
                    continue
                any_pages[k].add(p["page"])
                if banded:
                    keys.add(k)
                    styled[k] = styled.get(k, False) or (line[1] >= body * 1.15 and line[1] - body >= 1)
        for k in keys:
            band_pages[k].append(p["page"])

    drop: set[tuple[int, str]] = set()
    if len(pages) >= 5:
        everywhere = max(4, math.ceil(0.4 * len(pages)))
        for k, pnos in any_pages.items():
            if len(pnos) >= everywhere and len(re.findall(r"[a-z]", k)) >= 3:
                drop.update((pno, k) for pno in pnos)
    threshold = max(3, math.ceil(0.10 * len(pages)))
    for k, pnos in band_pages.items():
        if len(pnos) < threshold and not is_page_label(k):
            continue
        partial = len(pnos) < 0.5 * len(pages)
        for i, pno in enumerate(pnos):
            run_start = i == 0 or pnos[i - 1] != pno - 1
            if styled[k] and partial and run_start and (pno, k) not in drop:
                continue
            drop.add((pno, k))
    return drop


def inside(bbox: list[float], box: list[float], tol: float = 2.0) -> bool:
    """True if bbox's center lies within box (table cells come out as blocks)."""
    cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    return box[0] - tol <= cx <= box[2] + tol and box[1] - tol <= cy <= box[3] + tol


def is_chart_debris(block: dict[str, Any], body: float) -> bool:
    """Axis ticks, data labels and legends left behind by charts."""
    text = " ".join(line[0] for line in block["lines"])
    max_size = max(line[1] for line in block["lines"])
    if not re.search(r"[A-Za-z]{3,}", text) and max_size <= body * 1.3:
        return True
    return max_size < body * 0.75 and len(text) < 60


def order_blocks(blocks: list[dict[str, Any]], min_gutter: float = 4.0) -> list[dict[str, Any]]:
    """Reading order for one page by recursive XY-cut, columns before rows.

    PyMuPDF returns blocks in content-stream order, which on designed reports
    often puts titles, sidebars and callout boxes after the body. A clean
    vertical gutter splits columns (read left to right); otherwise the region is
    cut horizontally next to a full-width block (title, banner, footnote), so two
    columns whose paragraph gaps happen to line up are not interleaved.
    """
    if len(blocks) <= 1:
        return list(blocks)

    def cuts(items: list[dict[str, Any]], lo: int, hi: int, gap: float) -> list[list[dict[str, Any]]]:
        items = sorted(items, key=lambda b: b["bbox"][lo])
        groups, edge = [[items[0]]], items[0]["bbox"][hi]
        for b in items[1:]:
            if b["bbox"][lo] - edge >= gap:
                groups.append([b])
            else:
                groups[-1].append(b)
            edge = max(edge, b["bbox"][hi])
        return groups

    columns = cuts(blocks, 0, 2, min_gutter)
    if len(columns) > 1:
        return [b for col in columns for b in order_blocks(col, min_gutter)]

    rows = cuts(blocks, 1, 3, 0.5)
    if len(rows) > 1:
        x0 = min(b["bbox"][0] for b in blocks)
        x1 = max(b["bbox"][2] for b in blocks)

        def wide(group: list[dict[str, Any]]) -> bool:
            return any(b["bbox"][2] - b["bbox"][0] >= 0.55 * (x1 - x0) for b in group)

        # Cut only where a band is (or touches) full width; merge the rest back.
        bands: list[list[dict[str, Any]]] = []
        for i, row in enumerate(rows):
            if bands and not wide(row) and not wide(bands[-1]):
                bands[-1].extend(row)
            else:
                bands.append(list(row))
        if len(bands) == 1:
            # Nothing spans the region: fall back to the widest horizontal gap.
            gaps = [rows[i + 1][0]["bbox"][1] - max(b["bbox"][3] for b in rows[i]) for i in range(len(rows) - 1)]
            k = gaps.index(max(gaps)) + 1
            bands = [[b for r in rows[:k] for b in r], [b for r in rows[k:] for b in r]]
        return [b for band in bands for b in order_blocks(band, min_gutter)]

    return sorted(blocks, key=lambda b: (b["bbox"][1], b["bbox"][0]))


# ---------------------------------------------------------------- tables

def clean_table(markdown: str) -> str:
    """Tidy find_tables() markdown: merged cells are repeated across the row,
    "ColN" placeholders fill missing headers, and <br> marks cell line breaks."""
    out = []
    for i, line in enumerate(markdown.strip().splitlines()):
        line = line.strip()
        if not line.startswith("|"):
            continue
        cells = [c.strip().replace("<br>", " ") for c in line[1:-1 if line.endswith("|") else None].split("|")]
        if i == 1 and all(re.fullmatch(r":?-+:?", c) for c in cells if c):
            out.append(line)
            continue
        if i == 0:
            cells = ["" if re.fullmatch(r"Col\d+", c) else c for c in cells]
        elif not any(cells):
            continue
        for j in range(len(cells) - 1, 0, -1):
            # Repeats of a long, non-numeric cell are one merged cell, not data.
            if cells[j] and cells[j] == cells[j - 1] and len(cells[j]) > 12 and re.search(r"[A-Za-z]{3}", cells[j]):
                cells[j] = ""
        out.append("|" + "|".join(cells) + "|")
    return "\n".join(out)


def split_table(markdown: str, max_chars: int = TABLE_MAX_CHARS) -> list[str]:
    """Split a long table by rows, repeating the header row in every piece."""
    if len(markdown) <= max_chars:
        return [markdown]
    lines = markdown.splitlines()
    head = lines[:2] if len(lines) > 1 and set(lines[1]) <= set("|-: ") else lines[:1]
    head_len = sum(len(h) + 1 for h in head)
    pieces: list[str] = []
    cur: list[str] = []
    cur_len = head_len
    for row in lines[len(head):]:
        if cur and cur_len + len(row) + 1 > max_chars:
            pieces.append("\n".join(head + cur))
            cur, cur_len = [], head_len
        cur.append(row)
        cur_len += len(row) + 1
    if cur:
        pieces.append("\n".join(head + cur))
    return pieces


# ---------------------------------------------------------------- elements

def page_elements(page: dict[str, Any], body: float, drop: set[tuple[int, str]], vocab: set[str]) -> list[Elem]:
    """Clean one page and return its headings, paragraphs and tables in order."""
    pno = page["page"]
    tables = page["tables"]
    blocks = []
    for b in page["blocks"]:
        if any(inside(b["bbox"], t["bbox"]) for t in tables):
            continue
        lines = [ln for ln in b["lines"] if (pno, norm_key(ln[0])) not in drop and norm_key(ln[0])]
        if in_band(b["bbox"], page["height"]):
            lines = [ln for ln in lines if not is_page_label(ln[0])]
        if not lines:
            continue
        nb = {"bbox": b["bbox"], "lines": lines}
        if not is_chart_debris(nb, body):
            blocks.append(nb)
    for t in tables:
        blocks.append({"bbox": t["bbox"], "lines": [], "table": t["markdown"]})

    elems: list[Elem] = []
    for b in order_blocks(blocks):
        if "table" in b:
            md = clean_table(b["table"])
            if md:
                elems.append(Elem("table", md, pno))
            continue
        lines = b["lines"]
        n = 0
        # Leading heading-styled lines form a heading (titles wrap onto 2-3 lines).
        while n < len(lines) and is_heading_line(lines[n], body) and lines[n][1:] == lines[0][1:]:
            n += 1
        # A long run of large/bold lines is emphasized copy (a lead paragraph),
        # and a lowercase next line means the "heading" is a wrapped sentence.
        if n > 3 or (n < len(lines) and lines[n][0].strip()[:1].islower()):
            n = 0
        if n:
            text = unspace(re.sub(r"\s+", " ", " ".join(ln[0] for ln in lines[:n])).strip())
            elems.append(Elem("heading", text, pno, (size_bucket(lines[0][1]), bool(lines[0][2]))))
        rest = join_lines([ln[0] for ln in lines[n:]], vocab)
        if rest:
            elems.append(Elem("para", rest, pno))
    return elems


def demote_weak_headings(elems: list[Elem], min_content: int = 200, min_share: float = 0.3) -> list[Elem]:
    """Turn font-detected "headings" that do not head anything back into text.

    Designed reports set stat callouts, chart titles and legends in large or
    bold type ("ZERO", "By Asset"). Real heading styles usually introduce some
    body text, so a style is kept only if at least `min_share` of its uses are
    followed by `min_content` characters before the next heading. A kept heading
    that is directly followed by a same-or-larger heading heads nothing and is
    demoted too.
    """
    heads = [i for i, e in enumerate(elems) if e.kind == "heading"]
    content: dict[int, int] = {}
    for n, i in enumerate(heads):
        end = heads[n + 1] if n + 1 < len(heads) else len(elems)
        content[i] = sum(len(e.text) for e in elems[i + 1:end])
    uses: dict[tuple[float, bool], list[int]] = defaultdict(list)
    for i in heads:
        uses[elems[i].style].append(content[i])
    good_styles = {st for st, cs in uses.items() if sum(c >= min_content for c in cs) >= max(1, min_share * len(cs))}

    kept = [i for i in heads if elems[i].style in good_styles]
    weak = set(heads) - set(kept)
    for n, i in enumerate(kept):
        nxt = kept[n + 1] if n + 1 < len(kept) else None
        has_text = any(elems[j].kind != "heading" or j in weak for j in range(i + 1, nxt or len(elems)))
        if not has_text and nxt is not None and elems[nxt].style >= elems[i].style:
            weak.add(i)
    return [Elem("para", e.text, e.page) if i in weak else e for i, e in enumerate(elems)]


# ---------------------------------------------------------------- sections

def clean_toc(toc: list[list[Any]], page_count: int) -> list[tuple[int, str, int]]:
    """Outline entries worth using; drops 'Slide 12'-style and out-of-range ones."""
    out = []
    for level, title, page in toc:
        title = re.sub(r"\s+", " ", re.sub(r"\s+Copy\s*\d*$", "", str(title))).strip()
        if not title or not 1 <= page <= page_count or not re.search(r"[A-Za-z]{2}", title):
            continue
        if re.fullmatch(r"(slide|page|p\.?|untitled|bookmark)\s*\d*", title, re.I):
            continue
        # Bookmarks named after layout files ("Report2023_P0717_en", "x.indd").
        if (" " not in title and "_" in title) or re.search(r"\.(indd|pdf|docx?|ai)$", title, re.I):
            continue
        out.append((int(level), title, int(page)))
    return out


def toc_usable(toc: list[tuple[int, str, int]]) -> bool:
    return len(toc) >= 3 and len({p for _, _, p in toc}) >= 3


def assign_sections(elems: list[Elem], toc: list[tuple[int, str, int]]) -> list[Unit]:
    """Give every paragraph and table a section path.

    Outline entries are placed at their matching heading on the target page
    (or the top of that page). Font-detected headings nest below the current
    outline entry, keyed by style: a heading closes every open heading whose
    style is the same or smaller.
    """
    starts: dict[int, list[tuple[int, str]]] = defaultdict(list)
    matched: set[int] = set()
    pos = 0
    for level, title, page in toc:
        key = norm_title(title)
        on_page = [i for i in range(pos, len(elems)) if elems[i].page == page]
        if not on_page:
            later = [i for i in range(pos, len(elems)) if elems[i].page >= page]
            if not later:
                continue
            on_page = later[:1]
        hit = next((i for i in on_page if elems[i].kind == "heading" and len(key) >= 3 and (
            norm_title(elems[i].text) == key
            or (min(len(key), len(norm_title(elems[i].text))) >= 8
                and (norm_title(elems[i].text).startswith(key) or key.startswith(norm_title(elems[i].text)))))), None)
        idx = hit if hit is not None else on_page[0]
        if hit is not None:
            matched.add(hit)
        starts[idx].append((level, title))
        pos = idx

    outline: list[tuple[int, str]] = []
    subs: list[tuple[tuple[float, bool], str]] = []
    units: list[Unit] = []
    for i, e in enumerate(elems):
        for level, title in starts.get(i, []):
            while outline and outline[-1][0] >= level:
                outline.pop()
            outline.append((level, title))
            subs = []
        if e.kind == "heading":
            if i not in matched:
                while subs and subs[-1][0] <= e.style:
                    subs.pop()
                subs.append((e.style, e.text))
            continue
        path = tuple([t for _, t in outline] + [t for _, t in subs])[:MAX_PATH_DEPTH]
        units.append(Unit("table" if e.kind == "table" else "text", e.text, e.page, path))
    return units


# ---------------------------------------------------------------- packing

def split_sentences(text: str, max_chars: int = CHUNK_MAX_CHARS) -> list[str]:
    """Sentence-ish pieces; bullets count as boundaries, overlong runs split on words."""
    parts = re.split(r"(?<=[.!?…])[\"”’)]?\s+(?=[A-Z0-9\"“(•])|\n+", text)
    out: list[str] = []
    for p in (p.strip() for p in parts):
        while len(p) > max_chars:
            cut = p.rfind(" ", 0, max_chars)
            cut = cut if cut > max_chars // 2 else max_chars
            out.append(p[:cut].strip())
            p = p[cut:].strip()
        if p:
            out.append(p)
    return out


def overlap_tail(sents: list[Sent], budget: int = CHUNK_OVERLAP_CHARS) -> list[Sent]:
    """Trailing whole sentences within budget, else the last words of the last one."""
    tail: list[Sent] = []
    size = 0
    for sent in reversed(sents):
        if size + len(sent[0]) + 1 > budget:
            break
        tail.insert(0, sent)
        size += len(sent[0]) + 1
    if not tail and sents:
        text, *rest = sents[-1]
        cut = text.find(" ", len(text) - budget)
        tail = [(text[cut + 1:] if cut >= 0 else text[-budget:], *rest)]  # type: ignore[list-item]
    return tail


def window_text(sents: list[Sent]) -> list[list[Sent]]:
    """Pack sentences into chunks of at most CHUNK_MAX_CHARS with overlap."""
    windows: list[list[Sent]] = []
    cur: list[Sent] = []
    fresh = 0  # sentences in cur that are not overlap
    for sent in sents:
        size = sum(len(x[0]) + 1 for x in cur)
        if fresh and size + len(sent[0]) > CHUNK_MAX_CHARS:
            windows.append(cur)
            cur = overlap_tail(cur)
            fresh = 0
        cur.append(sent)
        fresh += 1
    if fresh:
        windows.append(cur)
    if len(windows) > 1:
        # Fold a stub tail back into its predecessor (dropping the overlap copy).
        last_new = windows[-1][len(windows[-1]) - fresh:]
        if sum(len(x[0]) + 1 for x in windows[-2] + last_new) <= CHUNK_TAIL_MERGE_CHARS:
            windows[-2] = windows[-2] + last_new
            windows.pop()
    return windows


def common_prefix(paths: list[tuple[str, ...]]) -> tuple[str, ...]:
    out: list[str] = []
    for parts in zip(*paths):
        if any(p != parts[0] for p in parts):
            break
        out.append(parts[0])
    return tuple(out)


def split_units(units: list[Unit]) -> list[Unit]:
    """Pre-split so every piece fits: text on sentences to a parent, tables by
    rows to a chunk (a lone big table may exceed the parent cap; rows stay whole)."""
    pieces: list[Unit] = []
    for u in units:
        if u.kind == "table":
            pieces.extend(Unit("table", t, u.page, u.path) for t in split_table(u.text))
        elif len(u.text) > PARENT_MAX_CHARS:
            buf = ""
            for s in split_sentences(u.text):
                if buf and len(buf) + len(s) + 1 > PARENT_MAX_CHARS:
                    pieces.append(Unit("text", buf, u.page, u.path))
                    buf = ""
                buf = f"{buf} {s}".strip()
            if buf:
                pieces.append(Unit("text", buf, u.page, u.path))
        else:
            pieces.append(u)
    return pieces


def build_parents(units: list[Unit]) -> list[list[Unit]]:
    """Group units into parents of at most ~PARENT_MAX_CHARS.

    A parent normally holds one section. Small sibling sections (a run of short
    sub-headings like "Leaks", "Flaring") would each make a stub chunk, so a
    section under SMALL_SECTION_CHARS may share a parent with its neighbour when
    the two share at least the top-level heading.
    """
    pieces = split_units(units)
    run_size: list[int] = []
    i = 0
    while i < len(pieces):
        j = i
        while j < len(pieces) and pieces[j].path == pieces[i].path:
            j += 1
        run_size.extend([sum(len(p.text) for p in pieces[i:j])] * (j - i))
        i = j

    parents: list[list[Unit]] = []
    sizes: list[int] = []
    for k, u in enumerate(pieces):
        if parents:
            last = parents[-1][-1]
            same = last.path == u.path
            # Upper bound on the heading line parent_items() inserts on a section change.
            cost = len(u.text) + 2 + (0 if same else len(" › ".join(u.path)) + 2)
            small = run_size[k - 1] < SMALL_SECTION_CHARS or run_size[k] < SMALL_SECTION_CHARS
            fits = sizes[-1] + cost <= PARENT_MAX_CHARS
            if fits and (same or (small and common_prefix([g.path for g in parents[-1]] + [u.path]))):
                parents[-1].append(u)
                sizes[-1] += cost
                continue
        parents.append([u])
        sizes.append(len(u.text))
    return parents


def parent_items(group: list[Unit]) -> list[Unit]:
    """The group's units, with a heading line wherever the section changes, so a
    merged parent keeps its sub-headings ("Leaks") as searchable text."""
    base = common_prefix([u.path for u in group])
    out: list[Unit] = []
    prev = base
    for u in group:
        if u.path != prev:
            new = u.path[len(common_prefix([prev, u.path])):]
            if new:
                out.append(Unit("heading", " › ".join(new), u.page, u.path))
            prev = u.path
        out.append(u)
    return out


def chunk_document(ir: dict[str, Any]) -> tuple[list[Parent], list[Chunk], dict[str, Any]]:
    """Clean, sectionize and chunk one IR. Pure: no I/O."""
    sha = ir["sha256"]
    pages = [p for p in ir["pages"] if not p["need_ocr"] and (p["blocks"] or p["tables"])]
    body = body_size(pages)
    drop = find_running_lines(pages, body)
    vocab = doc_vocab(pages)
    elems = demote_weak_headings([e for p in pages for e in page_elements(p, body, drop, vocab)])
    toc = clean_toc(ir.get("toc", []), ir["page_count"])
    use_toc = toc_usable(toc)
    units = assign_sections(elems, toc if use_toc else [])

    parents: list[Parent] = []
    chunks: list[Chunk] = []

    def add_chunk(kind: str, text: str, path: tuple[str, ...], p0: int, p1: int, parent_id: str) -> None:
        seq = len(chunks)
        chunks.append(Chunk(f"{sha[:16]}-{seq:05d}", sha, seq, kind, path, p0, p1, text,
                            len(text) // CHARS_PER_TOKEN, parent_id))

    for group in build_parents(units):
        pid = f"{sha[:16]}-p{len(parents):04d}"
        items = parent_items(group)
        parents.append(Parent(pid, sha, common_prefix([u.path for u in group]), min(u.page for u in group),
                              max(u.page for u in group), "\n\n".join(u.text for u in items)))
        run: list[Sent] = []
        body_chars = 0  # run text that is not an inserted heading line

        def flush() -> None:
            nonlocal body_chars
            # A heading right before a table is already in the table's path, and
            # stray labels ("Since inclusion in 2021") are not worth a chunk.
            while run and run[-1] in heading_sents:
                run.pop()
            if body_chars >= MIN_TEXT_CHARS:
                for w in window_text(run):
                    add_chunk("text", " ".join(s[0] for s in w), common_prefix([s[2] for s in w]),
                              min(s[1] for s in w), max(s[1] for s in w), pid)
            run.clear()
            body_chars = 0

        heading_sents: list[Sent] = []
        for u in items:
            if u.kind == "table":
                flush()
                add_chunk("table", u.text, u.path, u.page, u.page, pid)
            elif u.kind == "heading":
                heading_sents.append((u.text, u.page, u.path))
                run.append(heading_sents[-1])
            else:
                sents = split_sentences(u.text)
                run.extend((t, u.page, u.path) for t in sents)
                body_chars += sum(map(len, sents))
        flush()

    stats = {"body_size": body, "sections_from": "toc" if use_toc else "fonts",
             "headings": sum(e.kind == "heading" for e in elems)}
    return parents, chunks, stats


# ---------------------------------------------------------------- driver

def process(sha256: str, ir_path: Path, out_path: Path) -> dict[str, Any]:
    """Chunk one document and write its file. Runs in a worker process."""
    if not ir_path.exists():
        return {"sha256": sha256, "skipped": "IR file missing"}
    try:
        parents, chunks, stats = chunk_document(read_ir(ir_path))
    except Exception as e:  # one malformed IR must not stop the batch
        return {"sha256": sha256, "skipped": f"error: {type(e).__name__}: {e}"[:200]}
    if not chunks:
        return {"sha256": sha256, "skipped": "no extractable text (scanned or empty)"}
    write_chunk_file(out_path, parents, chunks)
    return {
        "sha256": sha256,
        "parents": len(parents),
        "text": sum(c.kind == "text" for c in chunks),
        "table": sum(c.kind == "table" for c in chunks),
        "tokens": [c.token_estimate for c in chunks],
        **stats,
    }


def summarize(results: list[dict[str, Any]], already: int) -> None:
    done = [r for r in results if "skipped" not in r]
    skipped = Counter(r["skipped"].split(":")[0] if r["skipped"].startswith("error") else r["skipped"]
                      for r in results if "skipped" in r)
    tokens = sorted(t for r in done for t in r["tokens"])
    text_n = sum(r["text"] for r in done)
    table_n = sum(r["table"] for r in done)
    print(f"Chunked {len(done)} docs: {sum(r['parents'] for r in done)} parents, "
          f"{text_n + table_n} chunks ({text_n} text, {table_n} table)")
    if tokens:
        p95 = tokens[min(len(tokens) - 1, int(0.95 * len(tokens)))]
        print(f"Tokens per chunk: mean {sum(tokens) / len(tokens):.0f}, median {tokens[len(tokens) // 2]}, p95 {p95}")
        print(f"Sections from outline: {sum(r['sections_from'] == 'toc' for r in done)}, "
              f"from fonts: {sum(r['sections_from'] == 'fonts' for r in done)}")
    print(f"Skipped {already} docs: chunk file exists (use --force)")
    for reason, n in skipped.most_common():
        print(f"Skipped {n} docs: {reason}")
    for r in results:
        if r.get("skipped", "").startswith("error"):
            print(f"  {r['sha256'][:12]} {r['skipped']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    # Read-only, because fetch may be writing to the manifest at the same time.
    # as_uri() percent-encodes the path; a raw "#" would end the URI early.
    conn = sqlite3.connect(f"{MANIFEST_PATH.as_uri()}?mode=ro", uri=True)
    rows = conn.execute("SELECT sha256, ir_path FROM documents WHERE ir_path IS NOT NULL ORDER BY sha256").fetchall()
    conn.close()

    todo, already = [], 0
    for sha, rel in rows:
        out = chunk_file_path(DATA_DIR, sha)
        if out.exists() and not args.force:
            already += 1
        else:
            todo.append((sha, DATA_DIR / rel, out))
    todo = todo[: args.limit] if args.limit else todo
    print(f"Chunking {len(todo)} documents")

    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(WORKERS) as pool:
        for i, r in enumerate(pool.map(process, *zip(*todo), chunksize=4) if todo else [], 1):
            results.append(r)
            if i % 50 == 0:
                print(f"  {i}/{len(todo)}", flush=True)
    summarize(results, already)


if __name__ == "__main__":
    main()
