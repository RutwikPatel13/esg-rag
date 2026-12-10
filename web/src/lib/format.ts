import type { IndexCode, Passage } from '../api/types';

export const INDEX_LABELS: Record<IndexCode, string> = {
  SP: 'S&P 500',
  MD: 'S&P 400',
  SM: 'S&P 600',
  EX: 'Outside the 1500',
};

const num = new Intl.NumberFormat('en-US');
export const fmtInt = (n: number) => num.format(Math.round(n));

export function pagesLabel(p: Pick<Passage, 'page_start' | 'page_end'>): string {
  return p.page_start === p.page_end ? `p. ${p.page_start}` : `pp. ${p.page_start}–${p.page_end}`;
}

/** "FY2022–2023", "FY2023", or "FY2021, 2023" for gaps. */
export function yearsLabel(years: number[]): string {
  const ys = [...new Set(years)].sort();
  if (!ys.length) return '';
  const contiguous = ys.every((y, i) => i === 0 || y === ys[i - 1] + 1);
  if (ys.length === 1) return `FY${ys[0]}`;
  return contiguous ? `FY${ys[0]}–${ys[ys.length - 1]}` : `FY${ys.join(', ')}`;
}

/** Compustat names carry listing suffixes ("ALBANY INTL CORP  -CL A"); trim the noise, keep the case. */
export function cleanFirmName(name: string): string {
  return name.replace(/\s+-?CL\s+[A-Z]\b/, '').replace(/\s{2,}/g, ' ').trim();
}

/** "search_ms" → "Search", "llm_ms" → "LLM", "rerank_ms" → "Rerank". */
export function timingLabel(key: string): string {
  const base = key.replace(/_ms$/, '').replace(/_/g, ' ');
  if (base.toLowerCase() === 'llm') return 'LLM';
  return base.charAt(0).toUpperCase() + base.slice(1);
}

export function fmtMs(ms: number): string {
  return ms >= 10_000 ? `${(ms / 1000).toFixed(1)} s` : `${fmtInt(ms)} ms`;
}
