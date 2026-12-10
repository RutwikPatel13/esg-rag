import { describe, expect, it } from 'vitest';
import { highlight, queryTerms } from './highlight';

describe('query highlighting', () => {
  it('drops stopwords and short words, keeps numbers, folds plurals', () => {
    expect(queryTerms('Which utilities plan to retire coal plants?')).toEqual(['utilit', 'retire', 'plant', 'plan', 'coal']);
    expect(queryTerms('Scope 3 Category 11')).toEqual(['category', 'scope', '11', '3']);
  });

  it('marks whole words that start with a query term', () => {
    const marked = highlight('Planned coal plant retirements; charcoal is unrelated.', 'retire coal plants').filter((s) => s.mark);
    expect(marked.map((s) => s.text)).toEqual(['coal', 'plant', 'retirements']);
  });

  it('keeps the full text intact', () => {
    const text = 'Methane intensity fell 20% (2019 baseline).';
    expect(highlight(text, 'methane 2019').map((s) => s.text).join('')).toBe(text);
  });

  it('returns one plain span when nothing matches or the query is empty', () => {
    expect(highlight('abc', '')).toEqual([{ text: 'abc', mark: false }]);
    expect(highlight('abc', 'xyz')).toEqual([{ text: 'abc', mark: false }]);
  });
});
