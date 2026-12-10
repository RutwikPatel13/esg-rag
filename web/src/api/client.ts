import { readSSE } from './sse';
import type {
  AnswerRequest,
  DoneEvent,
  Facets,
  FeedbackRequest,
  FeedbackResponse,
  Health,
  PassagesEvent,
  SearchRequest,
  SearchResponse,
} from './types';

/** An error worth showing to the researcher as-is. */
export class ApiError extends Error {
  constructor(
    message: string,
    readonly status?: number,
  ) {
    super(message);
    this.name = 'ApiError';
  }
}

type Fetch = typeof fetch;

// Mock mode swaps fetch itself, so the SSE parsing and error paths below run
// exactly as they do against the real server.
let fetchImpl: Fetch = (...args) => fetch(...args);
let mockReady: Promise<void> | null = null;
if (import.meta.env.VITE_MOCK === '1') {
  mockReady = import('../mocks/mockFetch').then((m) => {
    fetchImpl = m.mockFetch;
  });
}

export const isMock = import.meta.env.VITE_MOCK === '1';

async function request(path: string, init?: RequestInit): Promise<Response> {
  if (mockReady) await mockReady;
  let res: Response;
  try {
    res = await fetchImpl(`/api${path}`, init);
  } catch (err) {
    if (isAbort(err)) throw err;
    throw new ApiError("Can't reach the search server. Check that it is running, then try again.");
  }
  if (!res.ok) {
    let detail = `The server returned ${res.status}.`;
    try {
      const body = (await res.json()) as { detail?: unknown };
      if (typeof body.detail === 'string') detail = body.detail;
    } catch {
      /* non-JSON error body: keep the status message */
    }
    throw new ApiError(detail, res.status);
  }
  return res;
}

async function json<T>(path: string, body?: unknown, signal?: AbortSignal): Promise<T> {
  const res = await request(path, {
    method: body === undefined ? 'GET' : 'POST',
    headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
    signal,
  });
  return (await res.json()) as T;
}

export function isAbort(err: unknown): boolean {
  return err instanceof DOMException && err.name === 'AbortError';
}

export const getHealth = (signal?: AbortSignal) => json<Health>('/health', undefined, signal);
export const getFacets = (signal?: AbortSignal) => json<Facets>('/facets', undefined, signal);
export const search = (req: SearchRequest, signal?: AbortSignal) => json<SearchResponse>('/search', req, signal);
export const sendFeedback = (req: FeedbackRequest) => json<FeedbackResponse>('/feedback', req);

export interface StreamHandlers {
  onPassages(e: PassagesEvent): void;
  onToken(text: string): void;
  onDone(e: DoneEvent): void;
}

/** POST a question and dispatch its SSE events. Rejects on `error` events, network loss or an early close. */
export async function streamAnswer(req: AnswerRequest, handlers: StreamHandlers, signal: AbortSignal): Promise<void> {
  const res = await request('/answer/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
    body: JSON.stringify(req),
    signal,
  });
  if (!res.body) throw new ApiError('The server sent an empty answer stream.');
  try {
    for await (const ev of readSSE(res.body)) {
      const data = JSON.parse(ev.data) as unknown;
      switch (ev.event) {
        case 'passages':
          handlers.onPassages(data as PassagesEvent);
          break;
        case 'token':
          handlers.onToken((data as { text: string }).text);
          break;
        case 'done':
          handlers.onDone(data as DoneEvent);
          return;
        case 'error':
          throw new ApiError((data as { detail?: string }).detail || 'The answer failed on the server.');
      }
    }
  } catch (err) {
    if (err instanceof ApiError || isAbort(err)) throw err;
    if (signal.aborted) throw new DOMException('Aborted', 'AbortError');
    throw new ApiError('The connection dropped while the answer was being written. Try again.');
  }
  throw new ApiError('The answer stream ended before the answer was finished. Try again.');
}
