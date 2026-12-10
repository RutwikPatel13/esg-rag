import type { ReactNode } from 'react';
import type { Health } from '../api/types';
import { fmtInt } from '../lib/format';
import type { Mode } from '../lib/urlState';

// Questions read best as Ask; bare terms are what Search is for.
export const EXAMPLES: { text: string; mode: Mode }[] = [
  { text: 'What methane targets has ConocoPhillips set?', mode: 'ask' },
  { text: 'Which companies are producing sustainable aviation fuel?', mode: 'ask' },
  { text: 'Which utilities plan to retire coal plants?', mode: 'ask' },
  { text: 'SBTi validated targets', mode: 'search' },
  { text: 'Scope 3 Category 11 use of sold products', mode: 'search' },
];

interface Props {
  health: Health | null;
  /** Mode toggle, query input and filter pills, laid out by the hero. */
  children: ReactNode;
  onPick(text: string, mode: Mode): void;
}

export function Hero({ health, children, onPick }: Props) {
  const reports = health ? fmtInt(health.documents) : null;
  const passages = health ? fmtInt(health.chunks) : null;
  return (
    <section className="hero" aria-labelledby="hero-title">
      <h1 id="hero-title" className="hero-title">
        Ask the reports.
      </h1>
      <p className="hero-sub">
        Search {reports ?? 'the'} sustainability reports from S&amp;P 1500 companies and get answers that cite the page each fact came from.
      </p>
      <div className="hero-form">{children}</div>

      <div className="try">
        <span className="eyebrow" id="try-label">
          Try
        </span>
        <ul className="try-list" aria-labelledby="try-label">
          {EXAMPLES.map((e) => (
            <li key={e.text}>
              <button type="button" className="try-pill" onClick={() => onPick(e.text, e.mode)}>
                {e.text}
                <span className="visually-hidden"> ({e.mode === 'ask' ? 'Ask' : 'Search'})</span>
              </button>
            </li>
          ))}
        </ul>
      </div>

      <ol className="steps">
        <li>
          <h2 className="step-title">
            <span className="mono">01</span> · Find
          </h2>
          <p>Keyword and semantic search run together over {passages ? `${passages} passages` : 'every passage'}, then a reranker orders them.</p>
        </li>
        <li>
          <h2 className="step-title">
            <span className="mono">02</span> · Cite
          </h2>
          <p>Each fact in an answer links to its passage and opens the PDF at that page. Unsupported citations are removed.</p>
        </li>
        <li>
          <h2 className="step-title">
            <span className="mono">03</span> · Improve
          </h2>
          <p>Thumbs up or down on answers and passages are logged and reviewed into the test set that tunes ranking.</p>
        </li>
      </ol>
    </section>
  );
}
