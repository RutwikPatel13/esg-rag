import { useId, useState } from 'react';
import type { Health } from '../api/types';
import { fmtInt, yearsLabel } from '../lib/format';

export type HealthState = { status: 'loading' } | { status: 'ok'; data: Health } | { status: 'unreachable'; message: string };

export function Header({ health }: { health: HealthState }) {
  const [open, setOpen] = useState(false);
  const panelId = useId();

  let corpus = 'Loading corpus…';
  let problems: string[] = [];
  if (health.status === 'ok') {
    const h = health.data;
    corpus = `${fmtInt(h.documents)} reports · ${fmtInt(h.chunks)} passages · ${yearsLabel(h.fiscal_years)}`;
    if (!h.ok) problems = h.problems?.length ? h.problems : ['The server reported a problem without details.'];
  } else if (health.status === 'unreachable') {
    corpus = 'Server unreachable';
    problems = [health.message];
  }
  const state = health.status === 'loading' ? 'loading' : problems.length ? 'bad' : 'ok';

  return (
    <header className="masthead">
      <div className="masthead-inner">
        <a className="brand" href={location.pathname}>
          <span className="brand-name">ESG Report Search</span>
          <span className="brand-sub">S&amp;P 1500 sustainability reports</span>
        </a>
        <div className="corpus">
          {state === 'bad' ? (
            <button type="button" className="corpus-btn" aria-expanded={open} aria-controls={panelId} onClick={() => setOpen((o) => !o)}>
              <span className="dot dot-bad" aria-hidden="true" />
              <span>{corpus}</span>
              <span className="corpus-issue">{health.status === 'unreachable' ? 'offline' : 'degraded'}</span>
            </button>
          ) : (
            <span className="corpus-line">
              <span className={`dot dot-${state}`} aria-hidden="true" />
              {corpus}
            </span>
          )}
          {state === 'bad' && open && (
            <div id={panelId} className="health-panel" role="note">
              <p className="health-title">The search server reported:</p>
              <ul>
                {problems.map((p) => (
                  <li key={p}>{p}</li>
                ))}
              </ul>
            </div>
          )}
        </div>
      </div>
    </header>
  );
}
