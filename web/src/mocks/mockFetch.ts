// A stand-in for the FastAPI server (VITE_MOCK=1). It answers the same routes
// with the same shapes as docs/api.md, using real passages pulled from the
// FY2023 index, and streams answers as genuine SSE bytes split at random
// boundaries so the client's parser does real work.
//
// Demo hooks: a question containing "error" ends in an `error` event; a
// feedback comment containing "fail" gets a 500; `?mock=degraded` in the page
// URL makes /health report a problem.

import type {
  DoneEvent,
  Facets,
  Filters,
  Health,
  IndexCode,
  Passage,
  SearchRequest,
  AnswerRequest,
  FeedbackRequest,
} from '../api/types';
import data from './data.json';

type RawPassage = Omit<Passage, 'n' | 'score' | 'lexical_rank' | 'dense_rank'>;
type TopicKey = keyof typeof data.queries;

const firms = data.firms as Facets['firms'];
const firmIndex = new Map(firms.map((f) => [f.firm_id, f.sp_index as IndexCode]));
const NO_ANSWER = "The retrieved reports don't answer this.";

const TOPICS: { key: TopicKey; match: RegExp }[] = [
  { key: 'methane', match: /methane/i },
  { key: 'saf', match: /aviation|\bsaf\b/i },
  { key: 'coal', match: /coal/i },
  { key: 'sbti', match: /sbti|science.based/i },
  { key: 'scope3', match: /scope\s*3|category\s*11|sold products/i },
];

// Validated answers, written only from the first six passages of each topic.
const ANSWERS: Partial<Record<TopicKey, string>> = {
  methane:
    'ConocoPhillips (FY2023) has a near-zero methane emissions target for 2030 and says it remains on track to reach it through an emissions reduction plan across its Lower 48 assets, even after a site survey led it to revise its methane estimates upward [1]. Reducing methane emitted during natural gas and oil production is one of the climate issues the company prioritizes, alongside flaring and energy efficiency [2].',
  coal:
    'Several utilities in the index describe coal retirements:\n\n' +
    '- **Evergy** (FY2023): its 2024 integrated resource plan has coal falling from about 37 percent of nameplate capacity in 2024 to 26 percent by 2030, with further coal plant retirements planned early next decade [3].\n' +
    '- **Black Hills** (FY2023) has retired aging coal plants, and by 2030 will convert the Neil Simpson II coal plant to use natural gas as a dual fuel [1][2].\n' +
    '- **MDU Resources** (FY2023) no longer operates any wholly owned coal-fired generating facilities; Lewis & Clark Station Unit 1 ceased operations in early 2021 [4].\n' +
    '- **NRG Energy** (FY2023) reports about 36 GW of fossil fuel-fired capacity retired or divested since 2014 [6].',
  saf:
    'None of these passages describe a company producing sustainable aviation fuel; they describe buying and using it. American Airlines (FY2023) has a goal to use 10% SAF in 2030 and used 2.7 million gallons in 2023, its most in a single year but still less than 1% [5]. Alaska Air Group (FY2023) has worked with producers on SAF for over a decade and uses it today, but says not enough is available [2]. Amazon (FY2023) is sourcing lower-carbon aviation fuels such as SAF and using SAF credits to reduce its own airfreight emissions [3].',
};

const sleep = (ms: number, signal?: AbortSignal | null) =>
  new Promise<void>((resolve, reject) => {
    if (signal?.aborted) return reject(new DOMException('Aborted', 'AbortError'));
    const t = setTimeout(resolve, ms);
    signal?.addEventListener('abort', () => {
      clearTimeout(t);
      reject(new DOMException('Aborted', 'AbortError'));
    });
  });

const jsonResponse = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });

function allPassages(): RawPassage[] {
  const seen = new Set<string>();
  const out: RawPassage[] = [];
  for (const list of [...Object.values(data.queries), data.tables]) {
    for (const p of list as RawPassage[]) if (!seen.has(p.chunk_id) && seen.add(p.chunk_id)) out.push(p);
  }
  return out;
}

function retrieve(query: string, filters: Filters | undefined, k: number): { topic?: TopicKey; passages: Passage[] } {
  const topic = TOPICS.find((t) => t.match.test(query))?.key;
  let pool: RawPassage[];
  if (topic) {
    pool = data.queries[topic] as RawPassage[];
  } else {
    // Rough keyword overlap so free-form queries still return something plausible.
    const terms = query.toLowerCase().split(/\W+/).filter((t) => t.length > 3);
    const scored = allPassages().map((p) => ({
      p,
      s: terms.reduce((acc, t) => acc + (p.text.toLowerCase().includes(t) ? 1 : 0), p.kind === 'table' ? 0.5 : 0),
    }));
    pool = scored.sort((a, b) => b.s - a.s).map((x) => x.p);
  }
  const keep = (p: RawPassage) =>
    (!filters?.fiscal_years?.length || filters.fiscal_years.includes(p.fiscal_year)) &&
    (!filters?.firm_ids?.length || filters.firm_ids.includes(p.firm_id)) &&
    (!filters?.sp_indexes?.length || filters.sp_indexes.includes(firmIndex.get(p.firm_id) ?? 'EX'));
  const passages = pool
    .filter(keep)
    .slice(0, k)
    .map((p, i) => ({
      ...p,
      n: i + 1,
      score: Number((0.92 - i * 0.07).toFixed(3)),
      // Deterministic but varied, so both "why it matched" badges show up.
      lexical_rank: i % 4 === 2 ? null : ((i * 3) % 7) + 1,
      dense_rank: i % 5 === 3 ? null : ((i * 5) % 9) + 1,
    }));
  // A canned answer only holds if filtering left its numbering untouched.
  const canonical = topic ? (data.queries[topic] as RawPassage[]).slice(0, k).map((p) => p.chunk_id).join() : '';
  const intact = topic && passages.map((p) => p.chunk_id).join() === canonical;
  return { topic: intact ? topic : undefined, passages };
}

function sseStream(signal: AbortSignal | null | undefined, produce: (emit: (event: string, data: unknown) => Promise<void>) => Promise<void>) {
  const enc = new TextEncoder();
  return new ReadableStream<Uint8Array>({
    async start(controller) {
      const emit = async (event: string, payload: unknown) => {
        const bytes = enc.encode(`event: ${event}\ndata: ${JSON.stringify(payload)}\n\n`);
        const cut = 1 + Math.floor(Math.random() * (bytes.length - 1));
        controller.enqueue(bytes.slice(0, cut));
        await sleep(4, signal);
        controller.enqueue(bytes.slice(cut));
      };
      try {
        await produce(emit);
        controller.close();
      } catch (err) {
        controller.error(err);
      }
    },
  });
}

let queryCounter = 0;
let feedbackCounter = 0;

export async function mockFetch(input: RequestInfo | URL, init?: RequestInit): Promise<Response> {
  const url = new URL(typeof input === 'string' ? input : input instanceof URL ? input.href : input.url, location.href);
  const path = url.pathname.replace(/^\/api/, '');
  const body = init?.body ? JSON.parse(String(init.body)) : undefined;
  const signal = init?.signal;

  if (path === '/health') {
    await sleep(150, signal);
    const degraded = new URLSearchParams(location.search).get('mock') === 'degraded';
    const health: Health = {
      ok: !degraded,
      documents: 205,
      chunks: 20762,
      fiscal_years: [2022, 2023],
      llm_model: 'qwen3:4b-instruct',
      embed_model: 'ollama/snowflake-arctic-embed:33m',
      ...(degraded ? { problems: ['Ollama is not reachable at localhost:11434'] } : {}),
    };
    return jsonResponse(health);
  }

  if (path === '/facets') {
    await sleep(200, signal);
    const facets: Facets = {
      fiscal_years: [2022, 2023],
      indexes: [
        { code: 'SP', label: 'S&P 500' },
        { code: 'MD', label: 'S&P 400' },
        { code: 'SM', label: 'S&P 600' },
      ],
      firms,
    };
    return jsonResponse(facets);
  }

  if (path === '/search') {
    const req = body as SearchRequest;
    if (!req.query?.trim()) return jsonResponse({ detail: 'query must not be empty' }, 422);
    const t0 = performance.now();
    await sleep(500 + Math.random() * 500, signal);
    const { passages } = retrieve(req.query, req.filters, Math.min(req.k ?? 10, 30));
    return jsonResponse({
      query_id: `mock-q${++queryCounter}`,
      passages,
      timings: { search_ms: Math.round(performance.now() - t0) },
    });
  }

  if (path === '/answer/stream') {
    const req = body as AnswerRequest;
    if (!req.question?.trim()) return jsonResponse({ detail: 'question must not be empty' }, 422);
    const stream = sseStream(signal, async (emit) => {
      const t0 = performance.now();
      await sleep(1200, signal);
      const { topic, passages } = retrieve(req.question, req.filters, req.k ?? 6);
      const searchMs = Math.round(performance.now() - t0);
      await emit('passages', { query_id: `mock-q${++queryCounter}`, passages });
      const answer = topic ? ANSWERS[topic] : undefined;
      // The raw stream includes a citation outside the passage list, which the
      // validated text drops, so the swap on `done` is visible in the demo.
      const raw = answer ? answer.replace(/\[1\]/, '[1][9]') : NO_ANSWER;
      const t1 = performance.now();
      const pieces = raw.match(/\S+\s*|\s+/g) ?? [];
      for (let i = 0; i < pieces.length; i++) {
        await sleep(25 + Math.random() * 45, signal);
        await emit('token', { text: pieces[i] });
        if (/error/i.test(req.question) && i === 12) {
          await emit('error', { detail: 'The language model stopped responding (timed out after 120 s).' });
          return;
        }
      }
      const done: DoneEvent = answer
        ? {
            grounded: true,
            text: answer,
            citations: [...new Set([...answer.matchAll(/\[(\d+)\]/g)].map((m) => Number(m[1])))].map((n) => {
              const p = passages[n - 1];
              return { n, firm_name: p.firm_name, fiscal_year: p.fiscal_year, section: p.section_path.join(' › '), page: p.page_start, url: p.url };
            }),
            timings: { search_ms: searchMs, llm_ms: Math.round(performance.now() - t1) },
          }
        : { grounded: false, text: NO_ANSWER, citations: [], timings: { search_ms: searchMs, llm_ms: Math.round(performance.now() - t1) } };
      await emit('done', done);
    });
    return new Response(stream, { status: 200, headers: { 'Content-Type': 'text/event-stream' } });
  }

  if (path === '/feedback') {
    const req = body as FeedbackRequest;
    await sleep(350, signal);
    if (req.comment && /fail/i.test(req.comment)) return jsonResponse({ detail: 'Mock failure: the feedback was not saved.' }, 500);
    if (req.target === 'passage' && !req.chunk_id) return jsonResponse({ detail: 'chunk_id is required for passage feedback' }, 422);
    return jsonResponse({ ok: true, feedback_id: ++feedbackCounter });
  }

  return jsonResponse({ detail: `No mock route for ${path}` }, 404);
}
