// Marks the words of the query inside a passage so a reader can see at a
// glance where it matched. Words match by prefix, so "retire" also marks
// "retirement" and "targets" marks "target".

const STOP = new Set(
  'a an and are as at be by did do does for from has have how in into is it its of on or our set that the their them they this to was were what when where which who why will with within'.split(' '),
);

export function queryTerms(query: string): string[] {
  const terms = query
    .toLowerCase()
    .split(/[^\p{L}\p{N}]+/u)
    .filter((t) => (t.length >= 3 || /\d/.test(t)) && !STOP.has(t))
    .map((t) => (t.length >= 6 && t.endsWith('ies') ? t.slice(0, -3) : t.length >= 5 && t.endsWith('s') && !t.endsWith('ss') ? t.slice(0, -1) : t));
  // Longest first so the alternation prefers "emissions" over "emission".
  return [...new Set(terms)].sort((a, b) => b.length - a.length);
}

export type Span = { text: string; mark: boolean };

export function highlight(text: string, query: string): Span[] {
  const terms = queryTerms(query);
  if (!terms.length) return [{ text, mark: false }];
  const esc = terms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
  const re = new RegExp(`(?<![\\p{L}\\p{N}])(?:${esc.join('|')})[\\p{L}\\p{N}]*`, 'giu');
  const out: Span[] = [];
  let at = 0;
  for (const m of text.matchAll(re)) {
    if (m.index > at) out.push({ text: text.slice(at, m.index), mark: false });
    out.push({ text: m[0], mark: true });
    at = m.index + m[0].length;
  }
  if (at < text.length) out.push({ text: text.slice(at), mark: false });
  return out;
}
