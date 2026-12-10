import { describe, expect, it } from 'vitest';
import { EMPTY_STATE, parseQueryState, sameFilters, serializeQueryState, toFilters, type QueryState } from './urlState';

describe('URL state', () => {
  const full: QueryState = {
    q: 'Scope 3 Category 11 & use of sold products',
    mode: 'search',
    fiscalYears: [2022, 2023],
    indexes: ['SP', 'MD'],
    firmIds: ['007620', '187450'],
  };

  it('round-trips every field', () => {
    expect(parseQueryState(serializeQueryState(full))).toEqual(full);
  });

  it('writes readable, short links and omits defaults', () => {
    expect(serializeQueryState(full)).toBe('?q=Scope+3+Category+11+%26+use+of+sold+products&mode=search&fy=2022,2023&idx=SP,MD&firm=007620,187450');
    expect(serializeQueryState({ ...EMPTY_STATE, q: 'coal' })).toBe('?q=coal');
    expect(serializeQueryState(EMPTY_STATE)).toBe('');
  });

  it('parses an empty query string to the empty state', () => {
    expect(parseQueryState('')).toEqual(EMPTY_STATE);
  });

  it('drops invalid values instead of failing', () => {
    expect(parseQueryState('?mode=chat&fy=2023,abc,23&idx=sp,XX,SM&firm=7620,abc,1234567')).toEqual({
      q: '',
      mode: 'ask',
      fiscalYears: [2023],
      indexes: ['SP', 'SM'],
      firmIds: ['007620'],
    });
  });

  it('dedupes repeated values', () => {
    expect(parseQueryState('?fy=2023,2023&firm=007620,7620').firmIds).toEqual(['007620']);
  });

  it('builds API filters only from non-empty lists', () => {
    expect(toFilters(EMPTY_STATE)).toBeUndefined();
    expect(toFilters({ ...EMPTY_STATE, indexes: ['SP'] })).toEqual({ sp_indexes: ['SP'] });
  });

  it('compares filters regardless of order', () => {
    expect(sameFilters({ ...EMPTY_STATE, indexes: ['SP', 'MD'] }, { ...EMPTY_STATE, indexes: ['MD', 'SP'] })).toBe(true);
    expect(sameFilters({ ...EMPTY_STATE, fiscalYears: [2023] }, EMPTY_STATE)).toBe(false);
  });
});
