// Mirrors docs/api.md. Change the contract there first, then here.

export type IndexCode = 'SP' | 'MD' | 'SM' | 'EX';
export const INDEX_CODES: readonly IndexCode[] = ['SP', 'MD', 'SM', 'EX'];

export interface Filters {
  fiscal_years?: number[];
  firm_ids?: string[];
  sp_indexes?: IndexCode[];
}

export interface Passage {
  n: number;
  chunk_id: string;
  firm_id: string;
  firm_name: string;
  fiscal_year: number;
  section_path: string[];
  page_start: number;
  page_end: number;
  kind: 'text' | 'table';
  text: string;
  url: string;
  score: number;
  lexical_rank: number | null;
  dense_rank: number | null;
}

export interface Citation {
  n: number;
  firm_name: string;
  fiscal_year: number;
  section: string;
  page: number;
  url: string;
}

export type Timings = Record<string, number>;

export interface Health {
  ok: boolean;
  documents: number;
  chunks: number;
  fiscal_years: number[];
  llm_model: string;
  embed_model: string;
  problems?: string[];
}

export interface Facets {
  fiscal_years: number[];
  indexes: { code: IndexCode; label: string }[];
  firms: { firm_id: string; name: string; sp_index: IndexCode; fiscal_years: number[] }[];
}

export type Firm = Facets['firms'][number];

export interface SearchRequest {
  query: string;
  filters?: Filters;
  k?: number;
  rerank?: boolean;
}

export interface SearchResponse {
  query_id: string;
  passages: Passage[];
  timings: Timings;
}

export interface AnswerRequest {
  question: string;
  filters?: Filters;
  k?: number;
}

export interface PassagesEvent {
  query_id: string;
  passages: Passage[];
}

export interface DoneEvent {
  grounded: boolean;
  text: string;
  citations: Citation[];
  timings: Timings;
}

export interface FeedbackRequest {
  query_id: string;
  target: 'answer' | 'passage';
  chunk_id?: string;
  rating: 1 | -1;
  comment?: string;
}

export interface FeedbackResponse {
  ok: true;
  feedback_id: number;
}
