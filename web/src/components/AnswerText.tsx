import { Fragment, useId } from 'react';
import type { Citation, Passage } from '../api/types';
import { parseAnswer, type Inline } from '../lib/answerText';
import { cleanFirmName } from '../lib/format';

export interface CiteSource {
  n: number;
  firm: string;
  year: number;
  page: number;
}

/** Prefer the server's citation record; fall back to the passage itself. */
export function citeSources(citations: Citation[], passages: Passage[]): Map<number, CiteSource> {
  const m = new Map<number, CiteSource>();
  for (const p of passages) m.set(p.n, { n: p.n, firm: cleanFirmName(p.firm_name), year: p.fiscal_year, page: p.page_start });
  for (const c of citations) m.set(c.n, { n: c.n, firm: cleanFirmName(c.firm_name), year: c.fiscal_year, page: c.page });
  return m;
}

export interface CiteHandlers {
  /** Click: jump to the passage. */
  onCite(n: number): void;
  /** Hover or focus: point at the passage (null when the pointer or focus leaves). */
  onTarget?(n: number | null): void;
}

export function CitationChip({ source, onCite, onTarget }: { source: CiteSource } & CiteHandlers) {
  const tipId = useId();
  const tip = `${source.firm} · FY${source.year} · p. ${source.page}`;
  return (
    <span className="cite-wrap">
      <button
        type="button"
        className="cite"
        aria-label={`Passage ${source.n}`}
        aria-describedby={tipId}
        onClick={() => onCite(source.n)}
        onMouseEnter={() => onTarget?.(source.n)}
        onMouseLeave={() => onTarget?.(null)}
        onFocus={() => onTarget?.(source.n)}
        onBlur={() => onTarget?.(null)}
      >
        {source.n}
      </button>
      <span role="tooltip" id={tipId} className="cite-tip">
        {tip}
      </span>
    </span>
  );
}

function Inlines({ parts, sources, ...h }: { parts: Inline[]; sources: Map<number, CiteSource> } & CiteHandlers) {
  return (
    <>
      {parts.map((p, i) => {
        if (p.type === 'text') return <Fragment key={i}>{p.text}</Fragment>;
        if (p.type === 'strong') return <strong key={i}>{p.text}</strong>;
        return <CitationChip key={i} source={sources.get(p.n)!} {...h} />;
      })}
    </>
  );
}

/** The validated answer, with each [n] as a chip that jumps to passage n. */
export function AnswerText({ text, sources, ...h }: { text: string; sources: Map<number, CiteSource> } & CiteHandlers) {
  const blocks = parseAnswer(text, (n) => sources.has(n));
  return (
    <div className="answer-text">
      {blocks.map((b, i) =>
        b.type === 'p' ? (
          <p key={i}>
            <Inlines parts={b.content} sources={sources} {...h} />
          </p>
        ) : (
          (() => {
            const List = b.type;
            return (
              <List key={i}>
                {b.items.map((item, j) => (
                  <li key={j}>
                    <Inlines parts={item} sources={sources} {...h} />
                  </li>
                ))}
              </List>
            );
          })()
        ),
      )}
    </div>
  );
}
