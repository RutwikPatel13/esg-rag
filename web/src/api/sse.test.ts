import { describe, expect, it } from 'vitest';
import { readSSE, SSEParser, type SSEEvent } from './sse';

const STREAM =
  'event: passages\ndata: {"query_id":"q1","passages":[]}\n\n' +
  'event: token\ndata: {"text":"Coal › gas"}\n\n' +
  ': keep-alive comment\n\n' +
  'event: done\ndata: {"grounded":true}\n\n';

function parseAll(chunks: string[]): SSEEvent[] {
  const p = new SSEParser();
  return [...chunks.flatMap((c) => p.push(c)), ...p.end()];
}

describe('SSEParser', () => {
  it('parses whole events in one chunk', () => {
    const events = parseAll([STREAM]);
    expect(events.map((e) => e.event)).toEqual(['passages', 'token', 'done']);
    expect(JSON.parse(events[1].data)).toEqual({ text: 'Coal › gas' });
  });

  it('gives the same result for every two-way split of the stream', () => {
    const expected = parseAll([STREAM]);
    for (let i = 1; i < STREAM.length; i++) {
      expect(parseAll([STREAM.slice(0, i), STREAM.slice(i)])).toEqual(expected);
    }
  });

  it('survives one character per chunk', () => {
    expect(parseAll(STREAM.split(''))).toEqual(parseAll([STREAM]));
  });

  it('handles CRLF and lone CR line endings, including a CRLF split across chunks', () => {
    const crlf = STREAM.replace(/\n/g, '\r\n');
    const cr = STREAM.replace(/\n/g, '\r');
    const expected = parseAll([STREAM]);
    expect(parseAll([crlf])).toEqual(expected);
    expect(parseAll([cr])).toEqual(expected);
    const cut = crlf.indexOf('\r\n') + 1; // between \r and \n
    expect(parseAll([crlf.slice(0, cut), crlf.slice(cut)])).toEqual(expected);
  });

  it('joins multi-line data with newlines and strips only one leading space', () => {
    expect(parseAll(['data: a\ndata:  b\ndata:c\n\n'])).toEqual([
      { event: 'message', data: 'a\n b\nc', id: undefined },
    ]);
  });

  it('ignores events without data and unknown fields', () => {
    expect(parseAll(['event: ping\n\nretry: 100\nfoo: bar\n\n'])).toEqual([]);
  });

  it('dispatches a final event that lacks the closing blank line', () => {
    expect(parseAll(['event: done\ndata: {}'])).toEqual([{ event: 'done', data: '{}', id: undefined }]);
  });

  it('strips a leading byte-order mark', () => {
    expect(parseAll(['﻿data: x\n\n'])[0].data).toBe('x');
  });
});

describe('readSSE', () => {
  it('decodes multi-byte characters split across byte chunks', async () => {
    const bytes = new TextEncoder().encode(STREAM);
    const at = new TextEncoder().encode(STREAM.slice(0, STREAM.indexOf('›'))).length + 1; // inside the 3-byte ›
    const body = new ReadableStream<Uint8Array>({
      start(c) {
        c.enqueue(bytes.slice(0, at));
        c.enqueue(bytes.slice(at));
        c.close();
      },
    });
    const events: SSEEvent[] = [];
    for await (const e of readSSE(body)) events.push(e);
    expect(JSON.parse(events[1].data).text).toBe('Coal › gas');
    expect(events).toHaveLength(3);
  });
});
