import { useState } from 'react';
import type { DoneEvent, Passage, Timings } from '../api/types';
import { cleanFirmName, fmtMs, timingLabel } from '../lib/format';
import type { Mode } from '../lib/urlState';
import { AnswerText, citeSources, type CiteHandlers } from './AnswerText';
import { Feedback } from './Feedback';
import { ArrowUpRight, Plus, SearchOff } from './Icons';
import { CardSkeleton, PassageCard, PassageRow, RowSkeleton } from './PassageCard';

export type Phase = 'retrieving' | 'writing' | 'done' | 'stopped' | 'error';

export interface Run {
  key: number;
  mode: Mode;
  query: string;
  phase: Phase;
  k: number;
  queryId?: string;
  passages?: Passage[];
  draft: string;
  done?: DoneEvent;
  error?: string;
  timings?: Timings;
}

export function statusMessage(run: Run): string {
  const n = run.passages?.length ?? 0;
  switch (run.phase) {
    case 'retrieving':
      return run.mode === 'ask' ? 'Finding passages…' : 'Searching…';
    case 'writing':
      return `Writing from ${n} passages · citations checked when done`;
    case 'done':
      if (run.mode === 'search') return n ? `${n} passages, best match first` : 'No passages found';
      if (!run.done?.grounded) return 'No answer found in the retrieved passages';
      return `Answer checked · cites ${run.done.citations.length} of ${n} passages`;
    case 'stopped':
      return 'Stopped';
    case 'error':
      return 'The request failed';
  }
}

export function TimingLine({ timings }: { timings?: Timings }) {
  const entries = Object.entries(timings ?? {}).filter(([, v]) => Number.isFinite(v));
  if (!entries.length) return null;
  return (
    <span className="timings mono">
      {entries.map(([k, v]) => `${timingLabel(k) === 'LLM' ? 'LLM' : timingLabel(k).toLowerCase()} ${fmtMs(v)}`).join(' · ')}
    </span>
  );
}

interface AnswerProps extends CiteHandlers {
  run: Run;
  onRetry(): void;
}

export function AnswerCard({ run, onRetry, onCite, onTarget }: AnswerProps) {
  const passages = run.passages ?? [];
  const sources = citeSources(run.done?.citations ?? [], passages);
  const done = run.phase === 'done' ? run.done : undefined;
  const cited = done?.citations.length ?? 0;

  return (
    <article className="answer-card" aria-labelledby="answer-label">
      <header className="answer-head">
        <h2 id="answer-label" className="eyebrow">
          Answer
        </h2>
        {done?.grounded && (
          <span className="grounded-pill">
            Grounded in {cited} passage{cited === 1 ? '' : 's'}
          </span>
        )}
        {run.phase === 'writing' && <span className="draft-pill">Draft</span>}
      </header>

      {run.phase === 'retrieving' && (
        <div className="answer-wait" aria-hidden="true">
          <div className="sk sk-line" />
          <div className="sk sk-line" />
          <div className="sk sk-line" />
          <div className="sk sk-line short" />
        </div>
      )}

      {run.phase === 'writing' && (
        <p className="answer-text draft-text">
          {/* Bold markers are noise in a draft; everything else stays as streamed. */}
          {run.draft.replace(/\*\*/g, '')}
          <span className="caret" aria-hidden="true" />
        </p>
      )}

      {done?.grounded && (
        <>
          <AnswerText text={done.text} sources={sources} onCite={onCite} onTarget={onTarget} />
          {done.citations.length > 0 && (
            <ol className="sources" aria-label="Sources">
              {done.citations.map((c) => (
                <li key={c.n}>
                  <button
                    type="button"
                    className="cite"
                    onClick={() => onCite(c.n)}
                    onMouseEnter={() => onTarget?.(c.n)}
                    onMouseLeave={() => onTarget?.(null)}
                    onFocus={() => onTarget?.(c.n)}
                    onBlur={() => onTarget?.(null)}
                    aria-label={`Show passage ${c.n}`}
                  >
                    {c.n}
                  </button>
                  <span className="src-firm">{cleanFirmName(c.firm_name)}</span>
                  <span className="src-meta mono">
                    FY{c.fiscal_year} · p. {c.page}
                  </span>
                  <a className="pdf-link" href={c.url} target="_blank" rel="noopener noreferrer">
                    Open PDF
                    <ArrowUpRight />
                    <span className="visually-hidden"> at page {c.page} (opens in a new tab)</span>
                  </a>
                </li>
              ))}
            </ol>
          )}
        </>
      )}

      {run.phase === 'stopped' && (
        <div className="stopped">
          {run.draft ? (
            <>
              <p className="note-line">Stopped before the answer was checked. Citations in this draft are unverified.</p>
              <p className="answer-text draft-text">{run.draft}</p>
            </>
          ) : (
            <p className="note-line">Stopped before an answer was written.</p>
          )}
        </div>
      )}

      {run.phase === 'error' && (
        <div className="error-box" role="alert">
          <p>{run.error}</p>
          <button type="button" className="btn btn-outline btn-small" onClick={onRetry}>
            Try again
          </button>
        </div>
      )}

      {(done || run.timings) && (
        <footer className="answer-foot">
          {done && run.queryId && (
            <Feedback key={run.queryId} queryId={run.queryId} target="answer" subject="This answer" prompt="Was this answer useful?" />
          )}
          <TimingLine timings={run.timings} />
        </footer>
      )}
    </article>
  );
}

export function RefusalCard({ run, onFilterCompany }: { run: Run; onFilterCompany(): void }) {
  const [telling, setTelling] = useState(false);
  const n = run.passages?.length ?? 0;
  return (
    <article className="refusal-card" aria-labelledby="refusal-title">
      <span className="refusal-icon">
        <SearchOff />
      </span>
      <h2 id="refusal-title" className="refusal-title">
        {run.done?.text}
      </h2>
      <p className="refusal-text">
        {n
          ? `None of the ${n} passages found supports an answer, so none was written. The closest ones are listed; narrowing to a company often helps.`
          : 'No passages matched the question and filters. Try other words or fewer filters.'}
      </p>
      <div className="refusal-actions">
        <button type="button" className="btn btn-outline" onClick={onFilterCompany}>
          <Plus />
          Filter by company
        </button>
        {!telling && run.queryId && (
          <button type="button" className="btn btn-ghost" onClick={() => setTelling(true)}>
            Expected an answer? Tell us
          </button>
        )}
      </div>
      {telling && run.queryId && <Feedback queryId={run.queryId} target="answer" subject="This refusal" startNegative />}
      <TimingLine timings={run.timings} />
    </article>
  );
}

interface ListProps {
  run: Run;
  cited: Set<number>;
  target: number | null;
  flash: { n: number; key: number } | null;
}

export function PassageColumn({ run, cited, target, flash }: ListProps) {
  const passages = run.passages;
  const refusal = run.mode === 'ask' && run.phase === 'done' && !!run.done && !run.done.grounded;
  // While the answer streams, and for a refusal, passages stay compact so the answer keeps the focus.
  const compact = run.mode === 'ask' && (run.phase === 'retrieving' || run.phase === 'writing' || refusal);
  const title = refusal ? 'Closest passages' : 'Passages';

  return (
    <section className="passage-col" aria-labelledby="passages-title">
      <div className="col-head">
        <h2 id="passages-title" className="eyebrow">
          {title}
          {passages ? ` · ${passages.length}` : ''}
        </h2>
        {passages && passages.length > 0 && !compact && <p className="col-note">Your ratings are logged and used to tune ranking.</p>}
      </div>

      {!passages && (run.phase === 'retrieving' || run.phase === 'writing') && (
        <ol className={compact ? 'rows' : 'passages'} aria-label="Loading passages">
          {Array.from({ length: run.k }, (_, i) => (compact ? <RowSkeleton key={i} /> : <CardSkeleton key={i} />))}
        </ol>
      )}

      {passages && passages.length === 0 && <p className="empty-result">No passages match. Remove a filter or rephrase the query.</p>}

      {passages && passages.length > 0 && compact && (
        <ol className="rows">
          {passages.map((p) => (
            <PassageRow key={`${run.queryId}-${p.chunk_id}`} passage={p} query={run.query} targeted={target === p.n} />
          ))}
        </ol>
      )}

      {passages && passages.length > 0 && !compact && (
        <ol className="passages">
          {passages.map((p) => (
            <PassageCard
              key={`${run.queryId}-${p.chunk_id}`}
              passage={p}
              queryId={run.queryId ?? ''}
              query={run.query}
              cited={cited.has(p.n)}
              targeted={target === p.n}
              flashKey={flash?.n === p.n ? flash.key : null}
            />
          ))}
        </ol>
      )}

      {!passages && (run.phase === 'stopped' || run.phase === 'error') && (
        <p className="empty-result">{run.phase === 'stopped' ? 'Stopped before passages arrived.' : 'No passages to show.'}</p>
      )}
    </section>
  );
}
