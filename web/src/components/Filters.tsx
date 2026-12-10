import { useEffect, useId, useRef, type ReactNode } from 'react';
import type { Facets, IndexCode } from '../api/types';
import { cleanFirmName, INDEX_LABELS } from '../lib/format';
import type { QueryState } from '../lib/urlState';
import { CompanyPicker } from './CompanyPicker';
import { Chevron, Close, Plus } from './Icons';

export type PillName = 'year' | 'index' | 'company';

interface Common {
  facets: Facets | null;
  state: QueryState;
  onChange(next: Partial<QueryState>): void;
}

const toggle = <T,>(xs: T[], x: T) => (xs.includes(x) ? xs.filter((y) => y !== x) : [...xs, x]);
const indexLabel = (facets: Facets | null, code: IndexCode) => facets?.indexes.find((i) => i.code === code)?.label ?? INDEX_LABELS[code];

function YearChecks({ facets, state, onChange }: Common) {
  const years = facets?.fiscal_years ?? [];
  if (!years.length) return <p className="muted small">Loading…</p>;
  return (
    <>
      {years.map((y) => (
        <label key={y} className="check">
          <input
            type="checkbox"
            checked={state.fiscalYears.includes(y)}
            onChange={() => onChange({ fiscalYears: toggle(state.fiscalYears, y).sort() })}
          />
          <span>FY{y}</span>
        </label>
      ))}
    </>
  );
}

function IndexChecks({ facets, state, onChange }: Common) {
  const indexes = facets?.indexes ?? [];
  if (!indexes.length) return <p className="muted small">Loading…</p>;
  return (
    <>
      {indexes.map((i) => (
        <label key={i.code} className="check">
          <input type="checkbox" checked={state.indexes.includes(i.code)} onChange={() => onChange({ indexes: toggle(state.indexes, i.code) })} />
          <span>{i.label}</span>
        </label>
      ))}
    </>
  );
}

/** Removable chips for every active filter. */
export function ActiveChips({ facets, state, onChange }: Common) {
  const firmName = (id: string) => {
    const f = facets?.firms.find((x) => x.firm_id === id);
    return f ? cleanFirmName(f.name) : `Company ${id}`;
  };
  const chips = [
    ...state.fiscalYears.map((y) => ({ key: `fy${y}`, label: `FY${y}`, remove: () => onChange({ fiscalYears: state.fiscalYears.filter((v) => v !== y) }) })),
    ...state.indexes.map((c) => ({ key: `idx${c}`, label: indexLabel(facets, c), remove: () => onChange({ indexes: state.indexes.filter((v) => v !== c) }) })),
    ...state.firmIds.map((id) => ({ key: `firm${id}`, label: firmName(id), remove: () => onChange({ firmIds: state.firmIds.filter((v) => v !== id) }) })),
  ];
  if (!chips.length) return null;
  return (
    <ul className="chips" aria-label="Active filters">
      {chips.map((c) => (
        <li key={c.key}>
          <button type="button" className="chip" onClick={c.remove} aria-label={`Remove filter: ${c.label}`}>
            {c.label}
            <Close size={12} />
          </button>
        </li>
      ))}
    </ul>
  );
}

function Pill({
  name,
  label,
  active,
  dashed,
  open,
  setOpen,
  children,
}: {
  name: PillName;
  label: ReactNode;
  active?: boolean;
  dashed?: boolean;
  open: boolean;
  setOpen(p: PillName | null): void;
  children: ReactNode;
}) {
  const id = useId();
  const wrap = useRef<HTMLDivElement>(null);
  const btn = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      if (!wrap.current?.contains(e.target as Node)) setOpen(null);
    };
    document.addEventListener('mousedown', onDown);
    return () => document.removeEventListener('mousedown', onDown);
  }, [open, setOpen]);

  return (
    <div
      className="pill-wrap"
      ref={wrap}
      onKeyDown={(e) => {
        if (e.key === 'Escape' && open) {
          e.stopPropagation();
          setOpen(null);
          btn.current?.focus();
        }
      }}
    >
      <button
        ref={btn}
        type="button"
        className={`pill${active ? ' is-active' : ''}${dashed ? ' is-dashed' : ''}`}
        aria-expanded={open}
        aria-controls={id}
        onClick={() => setOpen(open ? null : name)}
      >
        {dashed && <Plus />}
        {label}
        {!dashed && <Chevron />}
      </button>
      {open && (
        <div id={id} className="popover" role="group" aria-label={typeof label === 'string' ? label : name}>
          {children}
        </div>
      )}
    </div>
  );
}

interface PillsProps extends Common {
  open: PillName | null;
  setOpen(p: PillName | null): void;
  facetsError: string | null;
}

/** Compact filter row used with Ask results and on the start page. */
export function FilterPills({ facets, facetsError, state, onChange, open, setOpen }: PillsProps) {
  const yearLabel = !state.fiscalYears.length
    ? 'Any year'
    : state.fiscalYears.length === 1
      ? `FY${state.fiscalYears[0]}`
      : `${state.fiscalYears.length} years`;
  const idxLabel = !state.indexes.length
    ? 'Any index'
    : state.indexes.length === 1
      ? indexLabel(facets, state.indexes[0])
      : `${state.indexes.length} indexes`;
  return (
    <div className="filter-pills">
      <div className="pills" role="group" aria-label="Filters">
        <Pill name="year" label={yearLabel} active={state.fiscalYears.length > 0} open={open === 'year'} setOpen={setOpen}>
          <YearChecks facets={facets} state={state} onChange={onChange} />
        </Pill>
        <Pill name="index" label={idxLabel} active={state.indexes.length > 0} open={open === 'index'} setOpen={setOpen}>
          <IndexChecks facets={facets} state={state} onChange={onChange} />
        </Pill>
        <Pill name="company" label="Company" dashed open={open === 'company'} setOpen={setOpen}>
          <CompanyPicker
            firms={facets?.firms ?? null}
            selected={state.firmIds}
            autoFocus
            onAdd={(id) => onChange({ firmIds: [...state.firmIds, id] })}
            onDismiss={() => setOpen(null)}
          />
        </Pill>
        <ActiveChips facets={facets} state={state} onChange={onChange} />
      </div>
      {facetsError && <p className="filters-error">Filter options didn’t load. {facetsError}</p>}
    </div>
  );
}

/** Left column used with Search results. */
export function FilterSidebar({ facets, facetsError, state, onChange }: Common & { facetsError: string | null }) {
  const any = state.fiscalYears.length + state.indexes.length + state.firmIds.length > 0;
  return (
    <aside className="sidebar" aria-label="Filters">
      <fieldset className="side-group">
        <legend className="eyebrow">Fiscal year</legend>
        <YearChecks facets={facets} state={state} onChange={onChange} />
      </fieldset>
      <fieldset className="side-group">
        <legend className="eyebrow">Index</legend>
        <IndexChecks facets={facets} state={state} onChange={onChange} />
      </fieldset>
      <div className="side-group">
        <CompanyPicker firms={facets?.firms ?? null} selected={state.firmIds} onAdd={(id) => onChange({ firmIds: [...state.firmIds, id] })} />
      </div>
      {facetsError && <p className="filters-error">Filter options didn’t load. {facetsError}</p>}
      <button type="button" className="link-btn" disabled={!any} onClick={() => onChange({ fiscalYears: [], indexes: [], firmIds: [] })}>
        Clear filters
      </button>
    </aside>
  );
}
