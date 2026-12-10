// Table passages arrive as pipe-table markdown from the PDF parser, e.g.
//   |Metric|2023|
//   |---|---:|
//   |**Scope 1**|65,675 tCO2e|
// This splits a passage into prose and tables and parses the tables into cells.

export type Align = 'left' | 'center' | 'right' | null;

export interface Table {
  header: string[];
  align: Align[];
  rows: string[][];
}

export type TableBlock = { type: 'text'; text: string } | { type: 'table'; table: Table };

const isRow = (line: string) => line.trim().startsWith('|');
const SEPARATOR_CELL = /^\s*:?-{1,}:?\s*$/;

/** Split one row on unescaped pipes, dropping the empty edges outside the outer pipes. */
export function splitRow(line: string): string[] {
  let s = line.trim();
  if (s.startsWith('|')) s = s.slice(1);
  if (s.endsWith('|') && !s.endsWith('\\|')) s = s.slice(0, -1);
  const cells: string[] = [];
  let cur = '';
  for (let i = 0; i < s.length; i++) {
    if (s[i] === '\\' && s[i + 1] === '|') {
      cur += '|';
      i++;
    } else if (s[i] === '|') {
      cells.push(cur.trim());
      cur = '';
    } else cur += s[i];
  }
  cells.push(cur.trim());
  return cells;
}

function alignOf(cell: string): Align {
  const c = cell.trim();
  const l = c.startsWith(':');
  const r = c.endsWith(':');
  return l && r ? 'center' : r ? 'right' : l ? 'left' : null;
}

/** Parse consecutive pipe rows. Without a separator row the first row is still treated as the header. */
export function parseTable(lines: string[]): Table | null {
  const rows = lines.filter(isRow).map(splitRow);
  if (!rows.length) return null;
  const header = rows[0];
  let body = rows.slice(1);
  let align: Align[] = header.map(() => null);
  if (body.length && body[0].every((c) => SEPARATOR_CELL.test(c))) {
    align = header.map((_, i) => alignOf(body[0][i] ?? ''));
    body = body.slice(1);
  }
  const width = Math.max(header.length, ...body.map((r) => r.length));
  const pad = (r: string[]) => [...r, ...Array<string>(width - r.length).fill('')];
  return {
    header: pad(header),
    align: [...align, ...Array<Align>(width - align.length).fill(null)],
    rows: body.map(pad),
  };
}

export function splitTableBlocks(md: string): TableBlock[] {
  const blocks: TableBlock[] = [];
  let text: string[] = [];
  let rows: string[] = [];
  const flushText = () => {
    const t = text.join('\n').trim();
    if (t) blocks.push({ type: 'text', text: t });
    text = [];
  };
  const flushRows = () => {
    const table = rows.length ? parseTable(rows) : null;
    if (table) blocks.push({ type: 'table', table });
    rows = [];
  };
  for (const line of md.split(/\r?\n/)) {
    if (isRow(line)) {
      flushText();
      rows.push(line);
    } else {
      flushRows();
      text.push(line);
    }
  }
  flushRows();
  flushText();
  return blocks;
}

export type CellPart = { type: 'text'; text: string } | { type: 'strong'; text: string } | { type: 'br' };

/**
 * Inline markup inside a cell. Strikethrough (~~) from the parser marks
 * glyph-run artifacts, not deleted text, so it is dropped rather than drawn.
 */
export function parseCell(cell: string): CellPart[] {
  const parts: CellPart[] = [];
  const clean = cell.replace(/~~/g, '');
  const lines = clean.split(/<br\s*\/?>/i);
  lines.forEach((line, i) => {
    if (i > 0) parts.push({ type: 'br' });
    let at = 0;
    for (const m of line.matchAll(/\*\*(.+?)\*\*/g)) {
      if (m.index > at) parts.push({ type: 'text', text: line.slice(at, m.index) });
      parts.push({ type: 'strong', text: m[1] });
      at = m.index + m[0].length;
    }
    // Unpaired ** left over from the parser carries no meaning.
    const rest = line.slice(at).replace(/\*\*/g, '');
    if (rest) parts.push({ type: 'text', text: rest });
  });
  return parts;
}

/** Figures like "65,675", "(12.4)", "-3%", "$1.2" are right-aligned with tabular numerals. */
export function isNumeric(cell: string): boolean {
  return /^[(\-–+$€£]*\s?\d[\d,.\s]*\s?[%)]*$/.test(cell.replace(/[*~]/g, '').trim());
}
