import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { AnswerText, type CiteSource } from '../components/AnswerText';
import { citedNumbers, parseAnswer, parseInline } from './answerText';

describe('citation parsing', () => {
  it('splits text and [n] citations', () => {
    expect(parseInline('Coal falls to 26% by 2030 [3]. Retired [1][2].')).toEqual([
      { type: 'text', text: 'Coal falls to 26% by 2030 ' },
      { type: 'cite', n: 3 },
      { type: 'text', text: '. Retired ' },
      { type: 'cite', n: 1 },
      { type: 'cite', n: 2 },
      { type: 'text', text: '.' },
    ]);
  });

  it('expands [1, 2] into two citations', () => {
    expect(parseInline('x [1, 2]').filter((p) => p.type === 'cite')).toEqual([
      { type: 'cite', n: 1 },
      { type: 'cite', n: 2 },
    ]);
  });

  it('leaves numbers without a passage as plain text', () => {
    expect(parseInline('see [9] and [2]', (n) => n <= 6)).toEqual([
      { type: 'text', text: 'see [9] and ' },
      { type: 'cite', n: 2 },
    ]);
  });

  it('does not treat other brackets as citations', () => {
    expect(parseInline('Scope [a] and [2030 target]')).toEqual([{ type: 'text', text: 'Scope [a] and [2030 target]' }]);
  });

  it('parses bold, paragraphs and bullet lists', () => {
    const blocks = parseAnswer('Utilities:\n\n- **Evergy** retires coal [3].\n- **NRG** [6]\n\nDone [1].');
    expect(blocks.map((b) => b.type)).toEqual(['p', 'ul', 'p']);
    expect(citedNumbers(blocks)).toEqual([3, 6, 1]);
  });
});

describe('AnswerText rendering', () => {
  const sources = new Map<number, CiteSource>([
    [1, { n: 1, firm: 'BLACK HILLS CORP', year: 2023, page: 6 }],
    [3, { n: 3, firm: 'EVERGY INC', year: 2023, page: 8 }],
  ]);

  it('renders each citation as a button described by a firm · FY · page tooltip', () => {
    const html = renderToStaticMarkup(<AnswerText text="Coal declines [3][1]. Unknown [7]." sources={sources} onCite={() => {}} />);
    expect(html.match(/<button[^>]*class="cite"/g)).toHaveLength(2);
    expect(html).toContain('aria-label="Passage 3"');
    expect(html).toContain('EVERGY INC · FY2023 · p. 8');
    expect(html).toContain('Unknown [7].');
  });

  it('never injects HTML from the answer text', () => {
    const html = renderToStaticMarkup(<AnswerText text={'<img src=x onerror=alert(1)> [1]'} sources={sources} onCite={() => {}} />);
    expect(html).not.toContain('<img');
    expect(html).toContain('&lt;img');
  });
});
