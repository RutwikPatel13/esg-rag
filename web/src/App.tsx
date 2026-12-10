import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ApiError, getFacets, getHealth, isAbort, search, streamAnswer } from './api/client';
import type { Facets } from './api/types';
import { citedNumbers, parseAnswer } from './lib/answerText';
import { parseQueryState, sameFilters, serializeQueryState, toFilters, type QueryState } from './lib/urlState';
import { ActiveChips, FilterPills, FilterSidebar, type PillName } from './components/Filters';
import { Footer } from './components/Footer';
import { Header, type HealthState } from './components/Header';
import { Hero } from './components/Hero';
import { ModeToggle, QueryInput } from './components/QueryForm';
import { AnswerCard, PassageColumn, RefusalCard, statusMessage, type Run } from './components/Results';

const K = { ask: 6, search: 10 } as const;
const errorText = (err: unknown) => (err instanceof Error ? err.message : 'Something went wrong. Try again.');
const reducedMotion = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches;

export function App() {
  const [health, setHealth] = useState<HealthState>({ status: 'loading' });
  const [facets, setFacets] = useState<Facets | null>(null);
  const [facetsError, setFacetsError] = useState<string | null>(null);
  const [form, setForm] = useState<QueryState>(() => parseQueryState(location.search));
  const [run, setRun] = useState<Run | null>(null);
  const [ranWith, setRanWith] = useState<QueryState | null>(null);
  const [openPill, setOpenPill] = useState<PillName | null>(null);
  const [target, setTarget] = useState<number | null>(null);
  const [flash, setFlash] = useState<{ n: number; key: number } | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const runKey = useRef(0);

  const loadHealth = useCallback(() => {
    getHealth()
      .then((data) => setHealth({ status: 'ok', data }))
      .catch((err) => setHealth({ status: 'unreachable', message: errorText(err) }));
  }, []);

  useEffect(() => {
    loadHealth();
    getFacets()
      .then(setFacets)
      .catch((err) => setFacetsError(errorText(err)));
  }, [loadHealth]);

  // While the server is unhealthy, check again now and then so the dot clears by itself.
  useEffect(() => {
    if (health.status === 'loading' || (health.status === 'ok' && health.data.ok)) return;
    const t = setInterval(loadHealth, 30_000);
    return () => clearInterval(t);
  }, [health, loadHealth]);

  const execute = useCallback(
    (s: QueryState) => {
      abortRef.current?.abort();
      const ctrl = new AbortController();
      abortRef.current = ctrl;
      const key = ++runKey.current;
      const q = s.q.trim();
      const filters = toFilters(s);
      // Updates from a superseded run are dropped.
      const update = (fn: (r: Run) => Run) => setRun((r) => (r && r.key === key ? fn(r) : r));
      const fail = (err: unknown) => {
        if (isAbort(err)) update((r) => (r.phase === 'done' ? r : { ...r, phase: 'stopped' }));
        else update((r) => ({ ...r, phase: 'error', error: errorText(err) }));
        // A network-level failure (no HTTP status) may mean the server went away.
        if (!isAbort(err) && !(err instanceof ApiError && err.status)) loadHealth();
      };

      setFlash(null);
      setTarget(null);
      setOpenPill(null);
      setRanWith(s);
      setRun({ key, mode: s.mode, query: q, phase: 'retrieving', k: K[s.mode], draft: '' });

      if (s.mode === 'search') {
        search({ query: q, filters, k: K.search }, ctrl.signal)
          .then((res) => update((r) => ({ ...r, phase: 'done', queryId: res.query_id, passages: res.passages, timings: res.timings })))
          .catch(fail);
        return;
      }
      streamAnswer(
        { question: q, filters, k: K.ask },
        {
          onPassages: (e) => update((r) => ({ ...r, phase: 'writing', queryId: e.query_id, passages: e.passages })),
          onToken: (t) => update((r) => ({ ...r, draft: r.draft + t })),
          // The validated text replaces the draft entirely; the raw stream is never shown again.
          onDone: (d) => update((r) => ({ ...r, phase: 'done', done: d, draft: '', timings: d.timings })),
        },
        ctrl.signal,
      ).catch(fail);
    },
    [loadHealth],
  );

  // Open a shared link: run what the URL describes. Back and forward re-run too.
  useEffect(() => {
    const initial = parseQueryState(location.search);
    if (initial.q) execute(initial);
    const onPop = () => {
      const s = parseQueryState(location.search);
      setForm(s);
      if (s.q) execute(s);
      else {
        abortRef.current?.abort();
        setRun(null);
        setRanWith(null);
      }
    };
    window.addEventListener('popstate', onPop);
    return () => {
      window.removeEventListener('popstate', onPop);
      abortRef.current?.abort();
    };
  }, [execute]);

  const submit = (s: QueryState = form) => {
    if (!s.q.trim()) return;
    const url = serializeQueryState(s) || location.pathname;
    if (url !== location.search) history.pushState(null, '', url);
    execute(s);
  };

  const changeForm = (patch: Partial<QueryState>) => {
    const next = { ...form, ...patch };
    setForm(next);
    // Filters and mode go into the URL at once so the link can be copied; the query text waits for submit.
    history.replaceState(null, '', serializeQueryState({ ...next, q: ranWith?.q ?? '' }) || location.pathname);
  };

  const onCite = useCallback((n: number) => {
    const el = document.getElementById(`passage-${n}`);
    if (!el) return;
    el.scrollIntoView({ behavior: reducedMotion() ? 'auto' : 'smooth', block: 'center' });
    el.focus({ preventScroll: true });
    setFlash({ n, key: Date.now() });
  }, []);

  const cited = useMemo(() => {
    if (run?.phase !== 'done' || !run.done?.grounded || run.mode !== 'ask') return new Set<number>();
    return new Set(citedNumbers(parseAnswer(run.done.text)));
  }, [run]);

  const busy = run?.phase === 'retrieving' || run?.phase === 'writing';
  const stale = !!run && !!ranWith && !busy && (!sameFilters(form, ranWith) || form.mode !== ranWith.mode);
  const healthData = health.status === 'ok' ? health.data : null;

  const queryInput = (size: 'hero' | 'compact') => (
    <QueryInput
      query={form.q}
      mode={form.mode}
      busy={busy}
      size={size}
      onQuery={(q) => setForm((f) => ({ ...f, q }))}
      onSubmit={() => submit()}
      onStop={() => abortRef.current?.abort()}
    />
  );
  const pills = (
    <FilterPills facets={facets} facetsError={facetsError} state={form} onChange={changeForm} open={openPill} setOpen={setOpenPill} />
  );
  const isRefusal = run?.mode === 'ask' && run.phase === 'done' && run.done && !run.done.grounded;

  return (
    <div className="page">
      <a href="#q" className="skip-link">
        Skip to search
      </a>
      <Header health={health} />
      <main className="main">
        {!run ? (
          <Hero
            health={healthData}
            onPick={(text, mode) => {
              const s = { ...form, q: text, mode };
              setForm(s);
              submit(s);
            }}
          >
            <ModeToggle mode={form.mode} onMode={(mode) => changeForm({ mode })} />
            {queryInput('hero')}
            {pills}
          </Hero>
        ) : (
          <>
            <h1 className="visually-hidden">ESG Report Search: {run.query}</h1>
            <div className="toolbar">
              <ModeToggle mode={form.mode} onMode={(mode) => changeForm({ mode })} />
              {queryInput('compact')}
            </div>
            {run.mode === 'ask' && pills}

            <div className="status-bar">
              <p className={`status status-${run.phase}`} role="status" aria-live="polite">
                <span className="dot" aria-hidden="true" />
                {statusMessage(run)}
              </p>
              {stale && (
                <p className="stale">
                  Mode or filters changed since this result.{' '}
                  <button type="button" className="link-btn" onClick={() => submit()} disabled={!form.q.trim()}>
                    {form.mode === 'ask' ? 'Ask again' : 'Search again'}
                  </button>
                </p>
              )}
            </div>

            {run.mode === 'ask' ? (
              <div className="ask-layout" aria-busy={busy}>
                {isRefusal ? (
                  <RefusalCard run={run} onFilterCompany={() => setOpenPill('company')} />
                ) : (
                  <AnswerCard run={run} onCite={onCite} onTarget={setTarget} onRetry={() => ranWith && execute(ranWith)} />
                )}
                <PassageColumn run={run} cited={cited} target={target} flash={flash} />
              </div>
            ) : (
              <div className="search-layout" aria-busy={busy}>
                <FilterSidebar facets={facets} facetsError={facetsError} state={form} onChange={changeForm} />
                <div className="search-results">
                  <ActiveChips facets={facets} state={form} onChange={changeForm} />
                  {run.phase === 'error' && (
                    <div className="error-box" role="alert">
                      <p>{run.error}</p>
                      <button type="button" className="btn btn-outline btn-small" onClick={() => ranWith && execute(ranWith)}>
                        Try again
                      </button>
                    </div>
                  )}
                  <PassageColumn run={run} cited={cited} target={target} flash={flash} />
                </div>
              </div>
            )}
          </>
        )}
      </main>
      <Footer health={health} timings={run?.timings} />
    </div>
  );
}
