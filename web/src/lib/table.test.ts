import { describe, expect, it } from 'vitest';
import { isNumeric, parseCell, parseTable, splitRow, splitTableBlocks } from './table';

const REAL = `|Sustainability Metrics|Quantity|
|---|---|
|**Scope 1**1**:** Direct emissions from stationary combustion|65,675 metric tons of CO2 equivalent (tCO2e)|
|**Scope 2 (Location-based**~~**)**~~2**:** Indirect emissions|243,695 tCO2e|`;

describe('table renderer', () => {
  it('parses a real parser table with header, separator and rows', () => {
    const t = parseTable(REAL.split('\n'))!;
    expect(t.header).toEqual(['Sustainability Metrics', 'Quantity']);
    expect(t.rows).toHaveLength(2);
    expect(t.rows[1][1]).toBe('243,695 tCO2e');
  });

  it('reads column alignment from the separator', () => {
    const t = parseTable(['|a|b|c|d|', '|---|:--|--:|:-:|', '|1|2|3|4|'])!;
    expect(t.align).toEqual([null, 'left', 'right', 'center']);
  });

  it('pads ragged rows to the widest row', () => {
    const t = parseTable(['|a|b|', '|-|-|', '|1|', '|1|2|3|'])!;
    expect(t.header).toEqual(['a', 'b', '']);
    expect(t.rows).toEqual([
      ['1', '', ''],
      ['1', '2', '3'],
    ]);
  });

  it('treats the first row as header when there is no separator', () => {
    const t = parseTable(['|Year|MW|', '|2023|1,200|'])!;
    expect(t.header).toEqual(['Year', 'MW']);
    expect(t.rows).toEqual([['2023', '1,200']]);
  });

  it('keeps escaped pipes and empty cells', () => {
    expect(splitRow('| a \\| b || c |')).toEqual(['a | b', '', 'c']);
  });

  it('splits prose around a table', () => {
    const blocks = splitTableBlocks(`GHG inventory\n${REAL}\nNotes: 2023 data.`);
    expect(blocks.map((b) => b.type)).toEqual(['text', 'table', 'text']);
  });

  it('renders bold, drops parser strikethrough and handles <br>', () => {
    expect(parseCell('**Scope 2 (Location-based**~~**)**~~2')).toEqual([
      { type: 'strong', text: 'Scope 2 (Location-based' },
      { type: 'strong', text: ')' },
      { type: 'text', text: '2' },
    ]);
    expect(parseCell('a<br>b')).toEqual([{ type: 'text', text: 'a' }, { type: 'br' }, { type: 'text', text: 'b' }]);
  });

  it('spots numeric cells', () => {
    for (const c of ['65,675', '(12.4)', '-3%', '$1.2', '2023']) expect(isNumeric(c)).toBe(true);
    for (const c of ['tCO2e', 'Scope 1', '']) expect(isNumeric(c)).toBe(false);
  });
});
