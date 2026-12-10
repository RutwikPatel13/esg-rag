import { useEffect, useRef, type FormEvent } from 'react';
import type { Mode } from '../lib/urlState';
import { StopSquare } from './Icons';

export function ModeToggle({ mode, onMode }: { mode: Mode; onMode(m: Mode): void }) {
  return (
    <fieldset className="mode-toggle">
      <legend className="visually-hidden">Mode</legend>
      {(['ask', 'search'] as const).map((m) => (
        <label key={m} className="mode-opt">
          <input type="radio" name="mode" value={m} checked={mode === m} onChange={() => onMode(m)} />
          <span>{m === 'ask' ? 'Ask' : 'Search'}</span>
        </label>
      ))}
    </fieldset>
  );
}

interface Props {
  query: string;
  mode: Mode;
  busy: boolean;
  size: 'hero' | 'compact';
  onQuery(q: string): void;
  onSubmit(): void;
  onStop(): void;
}

export function QueryInput({ query, mode, busy, size, onQuery, onSubmit, onStop }: Props) {
  const input = useRef<HTMLTextAreaElement>(null);

  // Grow with the text so long questions stay readable without a scrollbar.
  useEffect(() => {
    const el = input.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${el.scrollHeight}px`;
  }, [query, size]);

  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (query.trim() && !busy) onSubmit();
  };

  return (
    <form className={`query query-${size}`} role="search" onSubmit={submit}>
      <label htmlFor="q" className="visually-hidden">
        {mode === 'ask' ? 'Question' : 'Search terms'}
      </label>
      <textarea
        id="q"
        ref={input}
        rows={1}
        value={query}
        maxLength={500}
        className={query ? 'has-text' : undefined}
        placeholder={mode === 'ask' ? 'Ask about targets, plans or metrics' : 'Search for a term, target or metric'}
        onChange={(e) => onQuery(e.target.value.replace(/\n/g, ' '))}
        onKeyDown={(e) => {
          if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) submit(e);
        }}
        autoComplete="off"
        spellCheck
      />
      {busy ? (
        <button type="button" className="btn btn-outline btn-query" onClick={onStop}>
          <StopSquare />
          Stop
        </button>
      ) : (
        <button type="submit" className="btn btn-primary btn-query" disabled={!query.trim()}>
          {mode === 'ask' ? 'Ask' : 'Search'}
        </button>
      )}
    </form>
  );
}
