import { useId, useMemo, useRef, useState } from 'react';
import type { Firm } from '../api/types';
import { cleanFirmName, INDEX_LABELS } from '../lib/format';

const MAX_OPTIONS = 8;

/** Prefix of the whole name beats prefix of a word beats substring; ties go alphabetical. */
export function rankFirms(firms: Firm[], text: string, exclude: Set<string>): Firm[] {
  const q = text.trim().toUpperCase();
  if (!q) return [];
  const scored: { f: Firm; s: number }[] = [];
  for (const f of firms) {
    if (exclude.has(f.firm_id)) continue;
    const name = f.name.toUpperCase();
    const s = name.startsWith(q) ? 0 : name.split(/[\s.&-]+/).some((w) => w.startsWith(q)) ? 1 : name.includes(q) ? 2 : f.firm_id.includes(q) ? 3 : -1;
    if (s >= 0) scored.push({ f, s });
  }
  return scored
    .sort((a, b) => a.s - b.s || a.f.name.localeCompare(b.f.name))
    .slice(0, MAX_OPTIONS)
    .map((x) => x.f);
}

interface Props {
  firms: Firm[] | null;
  selected: string[];
  onAdd(firmId: string): void;
  autoFocus?: boolean;
  /** Called on Escape with an empty input, so a popover can close. */
  onDismiss?(): void;
}

/** ARIA 1.2 combobox with a listbox popup; focus stays in the input, options are reached with arrow keys. */
export function CompanyPicker({ firms, selected, onAdd, autoFocus, onDismiss }: Props) {
  const [text, setText] = useState('');
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(0);
  const listId = useId();
  const inputRef = useRef<HTMLInputElement>(null);

  const options = useMemo(() => (firms ? rankFirms(firms, text, new Set(selected)) : []), [firms, text, selected]);
  const expanded = open && text.trim().length > 0;

  const choose = (f: Firm) => {
    onAdd(f.firm_id);
    setText('');
    setOpen(false);
    inputRef.current?.focus();
  };

  return (
    <div className="picker">
      <label htmlFor={`${listId}-input`} className="filter-label">
        Company
      </label>
      <div className="picker-field">
        <input
          id={`${listId}-input`}
          ref={inputRef}
          type="text"
          role="combobox"
          aria-expanded={expanded}
          aria-controls={listId}
          aria-autocomplete="list"
          aria-activedescendant={expanded && options[active] ? `${listId}-${options[active].firm_id}` : undefined}
          placeholder={firms ? 'Type a company name' : 'Loading companies…'}
          disabled={!firms}
          autoFocus={autoFocus}
          value={text}
          autoComplete="off"
          onChange={(e) => {
            setText(e.target.value);
            setActive(0);
            setOpen(true);
          }}
          onFocus={() => setOpen(true)}
          onBlur={() => setOpen(false)}
          onKeyDown={(e) => {
            if (e.key === 'ArrowDown' && options.length) {
              e.preventDefault();
              setOpen(true);
              setActive((a) => (a + 1) % options.length);
            } else if (e.key === 'ArrowUp' && options.length) {
              e.preventDefault();
              setActive((a) => (a - 1 + options.length) % options.length);
            } else if (e.key === 'Enter' && expanded && options[active]) {
              e.preventDefault();
              choose(options[active]);
            } else if (e.key === 'Escape') {
              if (expanded) setOpen(false);
              else if (text) setText('');
              else onDismiss?.();
            }
          }}
        />
        {expanded && (
          <ul className="picker-list" id={listId} role="listbox" aria-label="Matching companies">
            {options.length === 0 && (
              <li className="picker-empty" role="presentation">
                No indexed company matches “{text.trim()}”
              </li>
            )}
            {options.map((f, i) => (
              <li
                key={f.firm_id}
                id={`${listId}-${f.firm_id}`}
                role="option"
                aria-selected={i === active}
                className="picker-opt"
                // mousedown, not click: the input's blur would close the list first.
                onMouseDown={(e) => {
                  e.preventDefault();
                  choose(f);
                }}
                onMouseMove={() => setActive(i)}
              >
                <span className="firm-name">{cleanFirmName(f.name)}</span>
                <span className="picker-meta">{INDEX_LABELS[f.sp_index] ?? f.sp_index}</span>
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}
