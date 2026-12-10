import { INDEX_CODES, type Filters, type IndexCode } from '../api/types';

export type Mode = 'ask' | 'search';

/** Everything a shared link must reproduce. Arrays are always present (possibly empty). */
export interface QueryState {
  q: string;
  mode: Mode;
  fiscalYears: number[];
  indexes: IndexCode[];
  firmIds: string[];
}

export const EMPTY_STATE: QueryState = { q: '', mode: 'ask', fiscalYears: [], indexes: [], firmIds: [] };

const list = (v: string | null) => (v ? v.split(',').map((s) => s.trim()).filter(Boolean) : []);
const uniq = <T,>(xs: T[]) => [...new Set(xs)];

export function parseQueryState(search: string): QueryState {
  const p = new URLSearchParams(search);
  return {
    q: (p.get('q') ?? '').trim(),
    mode: p.get('mode') === 'search' ? 'search' : 'ask',
    fiscalYears: uniq(list(p.get('fy')).filter((s) => /^\d{4}$/.test(s)).map(Number)).sort(),
    indexes: uniq(list(p.get('idx')).map((s) => s.toUpperCase()).filter((s): s is IndexCode => INDEX_CODES.includes(s as IndexCode))),
    // GVKEYs are zero-padded to 6 characters; accept unpadded ids from hand-typed links.
    firmIds: uniq(list(p.get('firm')).filter((s) => /^\d{1,6}$/.test(s)).map((s) => s.padStart(6, '0'))),
  };
}

/** Returns "?q=…" (or "" for the empty state). Default values are left out to keep links short. */
export function serializeQueryState(s: QueryState): string {
  const p = new URLSearchParams();
  if (s.q.trim()) p.set('q', s.q.trim());
  if (s.mode !== 'ask') p.set('mode', s.mode);
  if (s.fiscalYears.length) p.set('fy', [...s.fiscalYears].sort().join(','));
  if (s.indexes.length) p.set('idx', s.indexes.join(','));
  if (s.firmIds.length) p.set('firm', s.firmIds.join(','));
  // URLSearchParams encodes commas as %2C; plain commas read better in a shared link.
  const qs = p.toString().replace(/%2C/g, ',');
  return qs ? `?${qs}` : '';
}

export function toFilters(s: QueryState): Filters | undefined {
  const f: Filters = {};
  if (s.fiscalYears.length) f.fiscal_years = s.fiscalYears;
  if (s.indexes.length) f.sp_indexes = s.indexes;
  if (s.firmIds.length) f.firm_ids = s.firmIds;
  return Object.keys(f).length ? f : undefined;
}

export function sameFilters(a: QueryState, b: QueryState): boolean {
  const eq = (x: unknown[], y: unknown[]) => x.length === y.length && [...x].sort().join() === [...y].sort().join();
  return eq(a.fiscalYears, b.fiscalYears) && eq(a.indexes, b.indexes) && eq(a.firmIds, b.firmIds);
}
