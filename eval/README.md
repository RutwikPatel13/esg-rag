# Retrieval evaluation

`golden_fy2023.jsonl` holds 50 hand-labelled questions over the FY2023
sustainability reports. `python -m esg_rag.evaluate` runs them through
`esg_rag.search.search` and scores the ranked hits.

## How the set was built

1. Listed parsed documents from `data/manifest.sqlite` (`documents.ir_path` →
   `candidates.sha256` → `firms`). Kept only documents claimed by a single firm
   whose name shows up throughout the text.
2. Read the cover pages of each document before using it. That check caught
   several wrong mappings: Liberty Energy → Liberty Latin America, Waste
   Management → GreenWaste, MP Materials → M.P. Evans, Quanta → a Japanese EMS
   table, Trinity → Trinity Industrial (Japan), Delta Air Lines → Delta
   Electronics, Paramount Global → Paramount Group, Calix → Calix Ltd/Leilac.
   None of these are used.
3. Searched the IR text with regexes (terms like OGMP 2.0, RE100, 45Q, coal
   retirement, Scope 1 tables), then read the matching pages and wrote each
   question from what the page says. Queries paraphrase the source and never
   copy a sentence from it.
4. Page numbers are 1-based IR pages (`page["page"]`), not the page numbers
   printed in the report. They often differ by one or more.

Mix: 12 lexical, 12 semantic, 10 table, 10 company, 6 multi. Within the
non-multi items, no company appears more than twice (a test checks this). Each
item's `notes` starts with `[Sector/Index]`.

## Schema

One JSON object per line:

| field | meaning |
|---|---|
| `id` | stable id, `lex-01`, `sem-03`, `tab-07`, `co-02`, `multi-01` |
| `query` | the researcher's question |
| `type` | `lexical` (exact term), `semantic` (paraphrase), `table` (number in a table), `company` (firm-filtered), `multi` (several docs) |
| `filters` | `SearchFilters` fields as lists, e.g. `{"fiscal_years":[2023],"firm_ids":["006338"]}`; `{}` = none |
| `relevant` | `[{"sha256", "firm_id", "pages": [int]}]`; one entry per document |
| `answer_hint` | short ground-truth answer, for answer-quality evals later |
| `notes` | `[Sector/Index]` plus caveats (parser quirks, partial lists) |

A hit is relevant when its `sha256` matches an entry and its
`[page_start, page_end]` overlaps one of that entry's pages. Recall counts
entries, so a multi item with 7 documents scores 3/7 if 3 of them show up.

## Running

```bash
python -m esg_rag.evaluate                    # all items, k=10, reranker on
python -m esg_rag.evaluate --no-rerank        # fused ranking only, for A/B
python -m esg_rag.evaluate --type table       # one type
python -m esg_rag.evaluate --worst 20         # longer failure list
pytest -q tests/test_evaluate.py              # metric unit tests + golden-file checks
```

Each run writes `eval/results/<UTC timestamp>.json` with run metadata
(including a hash of the golden file), overall and per-type recall@5/@10,
MRR@10 and nDCG@10, latency p50/p95, the worst queries with what came back
instead, and every item's top 10. Compare runs only when `golden_sha256`
matches.

## Adding items

- Read the page before writing the question. Record the IR page, not the
  printed one.
- Check the document really belongs to the firm (cover page, company name in
  the text). Until `esg_rag.verify` has accepted a mapping, treat it as
  unverified and say so in `notes`.
- Write the query in the researcher's words, not the report's.
- For `multi`, list every document you confirmed and write "partial" in
  `notes` if you know of others you didn't check.
- Keep ids stable. If you drop an item, retire its id rather than reusing it.
- Run `pytest -q tests/test_evaluate.py` afterwards. The size check
  (`== 50`) will need updating once the set grows.

**Researcher feedback.** When a researcher gives a result a thumbs-down, turn
it into a golden item: their query becomes `query`, the page they actually
needed becomes `relevant` (confirm it in the IR), and `notes` gets
`from feedback <date>`. Over time this makes the set reflect how researchers
really search, which matters more than how we guessed they would.
