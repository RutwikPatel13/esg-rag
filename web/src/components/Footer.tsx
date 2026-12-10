import { isMock } from '../api/client';
import type { Timings } from '../api/types';
import { fmtMs, timingLabel } from '../lib/format';
import type { HealthState } from './Header';

export function Footer({ health, timings }: { health: HealthState; timings?: Timings }) {
  const entries = Object.entries(timings ?? {}).filter(([, v]) => Number.isFinite(v));
  const h = health.status === 'ok' ? health.data : null;
  return (
    <footer className="site-foot">
      <dl className="foot-facts">
        {entries.length > 0 && (
          <div>
            <dt>Last request</dt>
            <dd>
              {entries.map(([k, v], i) => (
                <span key={k}>
                  {i > 0 && ', '}
                  {timingLabel(k)} {fmtMs(v)}
                </span>
              ))}
            </dd>
          </div>
        )}
        {h && (
          <>
            <div>
              <dt>Answers</dt>
              <dd>{h.llm_model}</dd>
            </div>
            <div>
              <dt>Embeddings</dt>
              <dd>{h.embed_model}</dd>
            </div>
          </>
        )}
        {isMock && (
          <div>
            <dt>Data</dt>
            <dd>Mock server (VITE_MOCK=1) with real FY2023 passages</dd>
          </div>
        )}
      </dl>
      <p className="foot-note">
        Everything runs locally. PDF links go to each company’s own copy of its report, which may have moved since it was indexed.
      </p>
    </footer>
  );
}
