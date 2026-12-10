import { useId, useState } from 'react';
import type { Passage } from '../api/types';
import { cleanFirmName, fmtInt, pagesLabel } from '../lib/format';
import { highlight } from '../lib/highlight';
import { Feedback } from './Feedback';
import { ArrowUpRight, Chevron } from './Icons';
import { TableView } from './TableView';

// Past this length a passage opens collapsed, so cards start at similar
// heights and the list doesn't jump about when results arrive.
const COLLAPSE_AT = 480;
const CRUMB_MAX = 60;

const ordinal = (n: number) => {
  const s = ['th', 'st', 'nd', 'rd'];
  const v = n % 100;
  return `${n}${s[(v - 20) % 10] || s[v] || s[0]}`;
};

const crumb = (s: string) => (s.length > CRUMB_MAX ? `${s.slice(0, CRUMB_MAX - 1).trimEnd()}…` : s);

function Marked({ text, query }: { text: string; query: string }) {
  return (
    <>
      {highlight(text, query).map((s, i) => (s.mark ? <mark key={i}>{s.text}</mark> : s.text))}
    </>
  );
}

function Crumbs({ path }: { path: string[] }) {
  return (
    <ol className="crumbs" aria-label="Section in report">
      {path.length === 0 ? (
        <li>No section heading</li>
      ) : (
        path.map((s, i) => (
          <li key={i} title={s.length > CRUMB_MAX ? s : undefined}>
            {crumb(s)}
          </li>
        ))
      )}
    </ol>
  );
}

function PdfLink({ p }: { p: Passage }) {
  return (
    <a className="pdf-link" href={p.url} target="_blank" rel="noopener noreferrer">
      Open PDF, p. {p.page_start}
      <ArrowUpRight />
      <span className="visually-hidden"> (opens in a new tab)</span>
    </a>
  );
}

interface Props {
  passage: Passage;
  queryId: string;
  query: string;
  cited: boolean;
  /** A citation chip is hovered or focused that points here. */
  targeted: boolean;
  /** Changes on each citation click, to replay the arrival flash. */
  flashKey: number | null;
}

export function PassageCard({ passage: p, queryId, query, cited, targeted, flashKey }: Props) {
  const isTable = p.kind === 'table';
  const long = isTable ? p.text.split('\n').length > 8 || p.text.length > 1000 : p.text.length > COLLAPSE_AT;
  const [expanded, setExpanded] = useState(false);
  const bodyId = useId();
  const titleId = useId();

  return (
    <li className="passage-item">
      <article
        id={`passage-${p.n}`}
        tabIndex={-1}
        className={`passage${targeted ? ' is-target' : ''}`}
        aria-labelledby={titleId}
      >
        {flashKey !== null && <span key={flashKey} className="flash" aria-hidden="true" />}
        <header className="p-head">
          <span className="rank" aria-hidden="true">
            {p.n}
          </span>
          <h3 id={titleId} className="p-firm">
            <span className="visually-hidden">Passage {p.n}: </span>
            {cleanFirmName(p.firm_name)}
          </h3>
          <span className="fy-pill">FY{p.fiscal_year}</span>
          {cited && <span className="cited-pill">Cited</span>}
          <span className="p-pages mono">{pagesLabel(p)}</span>
        </header>
        <Crumbs path={p.section_path} />

        <div id={bodyId} className={`p-body${long && !expanded ? ' is-collapsed' : ''}${isTable ? ' is-table' : ''}`}>
          {isTable ? (
            <TableView markdown={p.text} />
          ) : (
            <p className="p-text">
              <Marked text={p.text} query={query} />
            </p>
          )}
        </div>
        {long && (
          <button type="button" className="link-btn expand" aria-expanded={expanded} aria-controls={bodyId} onClick={() => setExpanded((e) => !e)}>
            {expanded ? 'Show less' : isTable ? 'Show the whole table' : `Show full passage · ${fmtInt(p.text.length)} characters`}
          </button>
        )}

        <footer className="p-foot">
          <ul className="badges" aria-label="Why it matched">
            {p.lexical_rank !== null && (
              <li className="badge badge-kw" title={`Ranked ${ordinal(p.lexical_rank)} by keyword match`}>
                keyword #{p.lexical_rank}
              </li>
            )}
            {p.dense_rank !== null && (
              <li className="badge badge-sem" title={`Ranked ${ordinal(p.dense_rank)} by meaning (vector search)`}>
                semantic #{p.dense_rank}
              </li>
            )}
            {isTable && <li className="badge badge-kw">table</li>}
          </ul>
          <PdfLink p={p} />
          {queryId && <Feedback queryId={queryId} target="passage" chunkId={p.chunk_id} subject={`Passage ${p.n}`} variant="ghost" />}
        </footer>
      </article>
    </li>
  );
}

/** One-line row: used while an answer streams and for a refusal's closest passages. Expands in place. */
export function PassageRow({ passage: p, query, targeted }: { passage: Passage; query: string; targeted: boolean }) {
  const [open, setOpen] = useState(false);
  const bodyId = useId();
  return (
    <li className={`row${targeted ? ' is-target' : ''}`} id={`passage-${p.n}`} tabIndex={-1}>
      <button type="button" className="row-btn" aria-expanded={open} aria-controls={bodyId} onClick={() => setOpen((o) => !o)}>
        <span className="rank rank-sm" aria-hidden="true">
          {p.n}
        </span>
        <span className="visually-hidden">Passage {p.n}: </span>
        <span className="p-firm">{cleanFirmName(p.firm_name)}</span>
        <span className="fy-pill">FY{p.fiscal_year}</span>
        <span className="row-section mono">{p.section_path[p.section_path.length - 1] ?? ''}</span>
        <span className="p-pages mono">{pagesLabel(p)}</span>
        <Chevron />
      </button>
      {open && (
        <div id={bodyId} className="row-body">
          <Crumbs path={p.section_path} />
          {p.kind === 'table' ? (
            <TableView markdown={p.text} />
          ) : (
            <p className="p-text">
              <Marked text={p.text} query={query} />
            </p>
          )}
          <PdfLink p={p} />
        </div>
      )}
    </li>
  );
}

export function RowSkeleton() {
  return (
    <li className="row is-skeleton" aria-hidden="true">
      <span className="rank rank-sm" />
      <span className="sk" style={{ width: '38%' }} />
      <span className="sk" style={{ width: '14%', marginLeft: 'auto' }} />
    </li>
  );
}

/** Placeholder with the footprint of a collapsed card. */
export function CardSkeleton() {
  return (
    <li className="passage-item" aria-hidden="true">
      <div className="passage is-skeleton">
        <div className="p-head">
          <span className="rank" />
          <span className="sk" style={{ width: '40%' }} />
        </div>
        <div className="sk sk-crumb" />
        <div className="sk-lines">
          {Array.from({ length: 5 }, (_, i) => (
            <div key={i} className="sk sk-line" />
          ))}
        </div>
        <div className="sk sk-foot" />
      </div>
    </li>
  );
}
