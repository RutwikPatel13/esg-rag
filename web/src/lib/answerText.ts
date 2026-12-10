// Turns the validated answer text into blocks of inline segments. The model is
// told to write prose with [n] citations; it sometimes adds short lists or
// **bold**, so those are handled too. Nothing here produces HTML strings.

export type Inline = { type: 'text'; text: string } | { type: 'strong'; text: string } | { type: 'cite'; n: number };

export type Block = { type: 'p'; content: Inline[] } | { type: 'ul' | 'ol'; items: Inline[][] };

// [2], [1][3] and [1, 2] all mean "passages 1 and 2"; split the list form apart.
const TOKEN = /\[(\d+(?:\s*,\s*\d+)*)\]|\*\*(.+?)\*\*/g;

/** `valid` limits which numbers become citations; others stay as literal text. */
export function parseInline(text: string, valid?: (n: number) => boolean): Inline[] {
  const out: Inline[] = [];
  const pushText = (t: string) => {
    if (!t) return;
    const last = out[out.length - 1];
    if (last?.type === 'text') last.text += t;
    else out.push({ type: 'text', text: t });
  };
  let at = 0;
  for (const m of text.matchAll(TOKEN)) {
    pushText(text.slice(at, m.index));
    at = m.index + m[0].length;
    if (m[2] !== undefined) {
      out.push({ type: 'strong', text: m[2] });
      continue;
    }
    const nums = m[1].split(',').map((s) => Number(s.trim()));
    if (valid && !nums.every(valid)) {
      pushText(m[0]);
      continue;
    }
    for (const n of nums) out.push({ type: 'cite', n });
  }
  pushText(text.slice(at));
  return out;
}

const BULLET = /^\s*[-*•]\s+/;
const NUMBERED = /^\s*\d+[.)]\s+/;

export function parseAnswer(text: string, valid?: (n: number) => boolean): Block[] {
  const blocks: Block[] = [];
  for (const para of text.trim().split(/\n\s*\n/)) {
    const lines = para.split('\n').filter((l) => l.trim());
    if (!lines.length) continue;
    let prose: string[] = [];
    let list: { type: 'ul' | 'ol'; items: Inline[][] } | null = null;
    const flushProse = () => {
      if (prose.length) blocks.push({ type: 'p', content: parseInline(prose.join(' '), valid) });
      prose = [];
    };
    for (const line of lines) {
      const kind = BULLET.test(line) ? 'ul' : NUMBERED.test(line) ? 'ol' : null;
      if (kind) {
        flushProse();
        if (!list || list.type !== kind) {
          list = { type: kind, items: [] };
          blocks.push(list);
        }
        list.items.push(parseInline(line.replace(kind === 'ul' ? BULLET : NUMBERED, ''), valid));
      } else if (list && /^\s{2,}/.test(line)) {
        // Indented continuation of the previous list item.
        list.items[list.items.length - 1].push({ type: 'text', text: ' ' }, ...parseInline(line.trim(), valid));
      } else {
        list = null;
        prose.push(line.trim());
      }
    }
    flushProse();
  }
  return blocks;
}

/** The distinct passage numbers cited, in order of first use. */
export function citedNumbers(blocks: Block[]): number[] {
  const seen = new Set<number>();
  const visit = (xs: Inline[]) => xs.forEach((x) => x.type === 'cite' && seen.add(x.n));
  for (const b of blocks) {
    if (b.type === 'p') visit(b.content);
    else b.items.forEach(visit);
  }
  return [...seen];
}
