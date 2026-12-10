import { Fragment } from 'react';
import { isNumeric, parseCell, splitTableBlocks, type Align } from '../lib/table';

function Cell({ text }: { text: string }) {
  return (
    <>
      {parseCell(text).map((p, i) =>
        p.type === 'br' ? <br key={i} /> : p.type === 'strong' ? <strong key={i}>{p.text}</strong> : <Fragment key={i}>{p.text}</Fragment>,
      )}
    </>
  );
}

const alignClass = (a: Align, text: string) => (a ? `al-${a}` : isNumeric(text) ? 'al-num' : undefined);

/** A table passage: markdown pipe tables become real tables; any prose around them stays prose. */
export function TableView({ markdown }: { markdown: string }) {
  return (
    <>
      {splitTableBlocks(markdown).map((b, i) =>
        b.type === 'text' ? (
          <p key={i} className="table-note">
            {b.text}
          </p>
        ) : (
          <div key={i} className="table-scroll" tabIndex={0} role="region" aria-label="Table from the report">
            <table>
              {b.table.header.some(Boolean) && (
                <thead>
                  <tr>
                    {b.table.header.map((h, j) => (
                      <th key={j} scope="col" className={b.table.align[j] ? `al-${b.table.align[j]}` : undefined}>
                        <Cell text={h} />
                      </th>
                    ))}
                  </tr>
                </thead>
              )}
              <tbody>
                {b.table.rows.map((row, r) => (
                  <tr key={r}>
                    {row.map((c, j) => (
                      <td key={j} className={alignClass(b.table.align[j], c)}>
                        <Cell text={c} />
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ),
      )}
    </>
  );
}
