"""Retrieval evaluation against the hand-built golden set.

Runs every golden query through `esg_rag.search.search` with that query's
filters, scores the ranked hits against page-level relevance labels, and writes
a JSON report to eval/results/<UTC timestamp>.json.

Usage:
    python -m esg_rag.evaluate                    # all items, k=10, reranker on
    python -m esg_rag.evaluate --no-rerank        # fused ranking only
    python -m esg_rag.evaluate --type lexical     # one query type
    python -m esg_rag.evaluate --k 20 --worst 15  # deeper list, longer failure list

Metrics (all @5/@10 cut-offs apply to the returned list, so --k below 10 caps them):
    recall@k  share of an item's relevant entries found in the top k. An entry is
              one (sha256, pages) record in `relevant`, so a multi-doc item gets
              partial credit for each document it surfaces.
    MRR@10    1 / rank of the first relevant hit.
    nDCG@10   binary gains, counting each relevant entry once (see `ndcg_at_k`).
    latency   wall-clock time per `search` call, p50 and p95, in milliseconds.

The metric functions are pure and importable; the researcher-feedback loop is
expected to reuse them on its own labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from esg_rag.config import PROJECT_ROOT
from esg_rag.models import Hit, SearchFilters

GOLDEN_PATH = PROJECT_ROOT / "eval" / "golden_fy2023.jsonl"
RESULTS_DIR = PROJECT_ROOT / "eval" / "results"
TYPES = ("lexical", "semantic", "table", "company", "multi")
CUTOFFS = (5, 10)

SearchFn = Callable[..., list[Hit]]


class PageSpan(Protocol):
    """The three Hit fields relevance depends on; lets tests and feedback rows stand in for Hit."""

    sha256: str
    page_start: int
    page_end: int


@dataclass(frozen=True)
class Relevant:
    sha256: str
    firm_id: str
    pages: tuple[int, ...]  # 1-based IR page numbers


@dataclass(frozen=True)
class GoldenItem:
    id: str
    query: str
    type: str
    filters: SearchFilters | None
    relevant: tuple[Relevant, ...]
    answer_hint: str = ""
    notes: str = ""


@dataclass
class ItemResult:
    id: str
    type: str
    query: str
    metrics: dict[str, float]
    latency_ms: float
    expected: list[dict[str, Any]]
    returned: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None


# ---------------------------------------------------------------- loading


def filters_from_dict(d: dict[str, Any]) -> SearchFilters | None:
    """JSON filters → SearchFilters. An empty dict means "no filters", i.e. None."""
    if not d:
        return None
    unknown = set(d) - {"fiscal_years", "firm_ids", "sp_indexes"}
    if unknown:
        raise ValueError(f"unknown filter keys: {sorted(unknown)}")
    # SearchFilters is frozen and hashable, so lists from JSON become tuples.
    return SearchFilters(**{k: tuple(v) if v is not None else None for k, v in d.items()})


def parse_item(row: dict[str, Any]) -> GoldenItem:
    if row["type"] not in TYPES:
        raise ValueError(f"{row['id']}: type {row['type']!r} not in {TYPES}")
    if not row["relevant"]:
        raise ValueError(f"{row['id']}: no relevant entries")
    relevant = tuple(
        Relevant(r["sha256"], r["firm_id"], tuple(int(p) for p in r["pages"])) for r in row["relevant"]
    )
    return GoldenItem(
        id=row["id"],
        query=row["query"],
        type=row["type"],
        filters=filters_from_dict(row.get("filters") or {}),
        relevant=relevant,
        answer_hint=row.get("answer_hint", ""),
        notes=row.get("notes", ""),
    )


def load_golden(path: Path = GOLDEN_PATH) -> list[GoldenItem]:
    items = [parse_item(json.loads(line)) for line in path.read_text().splitlines() if line.strip()]
    ids = [i.id for i in items]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate ids in golden set")
    return items


# ---------------------------------------------------------------- pure metrics


def matches(hit: PageSpan, rel: Relevant) -> bool:
    """Same document and the hit's [page_start, page_end] overlaps a labelled page.

    Chunks can span pages, so overlap (not containment) is the right test: a
    chunk covering pp. 12-13 answers a question labelled p. 13.
    """
    if hit.sha256 != rel.sha256:
        return False
    return any(hit.page_start <= p <= hit.page_end for p in rel.pages)


def match_indices(hits: Sequence[PageSpan], relevant: Sequence[Relevant]) -> list[int | None]:
    """For each hit, the index of the first relevant entry it matches, or None."""
    out: list[int | None] = []
    for h in hits:
        out.append(next((i for i, r in enumerate(relevant) if matches(h, r)), None))
    return out


def recall_at_k(hits: Sequence[PageSpan], relevant: Sequence[Relevant], k: int) -> float:
    if not relevant:
        return 0.0
    found = {i for i in match_indices(hits[:k], relevant) if i is not None}
    return len(found) / len(relevant)


def mrr_at_k(hits: Sequence[PageSpan], relevant: Sequence[Relevant], k: int = 10) -> float:
    for rank, i in enumerate(match_indices(hits[:k], relevant), start=1):
        if i is not None:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(hits: Sequence[PageSpan], relevant: Sequence[Relevant], k: int = 10) -> float:
    """Binary-gain nDCG where each relevant entry earns gain only the first time it appears.

    Without the dedup, five chunks from the same labelled page would all score,
    and a list repeating one document could beat a list that finds every
    document of a multi item. The ideal list puts min(|relevant|, k) distinct
    hits at the top.
    """
    seen: set[int] = set()
    dcg = 0.0
    for rank, i in enumerate(match_indices(hits[:k], relevant), start=1):
        if i is not None and i not in seen:
            seen.add(i)
            dcg += 1.0 / math.log2(rank + 1)
    ideal = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (q in 0..100), same as numpy's default."""
    if not values:
        return float("nan")
    xs = sorted(values)
    pos = (len(xs) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def score_hits(hits: Sequence[PageSpan], relevant: Sequence[Relevant]) -> dict[str, float]:
    m = {f"recall@{k}": recall_at_k(hits, relevant, k) for k in CUTOFFS}
    m["mrr@10"] = mrr_at_k(hits, relevant, 10)
    m["ndcg@10"] = ndcg_at_k(hits, relevant, 10)
    return m


def mean_metrics(results: Sequence[ItemResult]) -> dict[str, float]:
    if not results:
        return {}
    keys = results[0].metrics.keys()
    return {k: statistics.fmean(r.metrics[k] for r in results) for k in keys}


# ---------------------------------------------------------------- running


def _hit_summary(h: Hit, relevant: Sequence[Relevant]) -> dict[str, Any]:
    return {
        "firm": h.firm_name,
        "firm_id": h.firm_id,
        "sha256": h.sha256[:12],
        "pages": [h.page_start, h.page_end],
        "kind": h.kind,
        "score": round(h.score, 4),
        "relevant": any(matches(h, r) for r in relevant),
        "text": " ".join(h.text.split())[:160],
    }


def evaluate_item(item: GoldenItem, search_fn: SearchFn, k: int, rerank: bool) -> ItemResult:
    expected = [{"firm_id": r.firm_id, "sha256": r.sha256[:12], "pages": list(r.pages)} for r in item.relevant]
    t0 = time.perf_counter()
    try:
        hits = search_fn(item.query, filters=item.filters, k=k, rerank=rerank)
    except Exception as e:  # one broken query shouldn't sink the run; it is counted and reported
        latency = (time.perf_counter() - t0) * 1000
        zero = {f"recall@{c}": 0.0 for c in CUTOFFS} | {"mrr@10": 0.0, "ndcg@10": 0.0}
        return ItemResult(item.id, item.type, item.query, zero, latency, expected, error=f"{type(e).__name__}: {e}")
    latency = (time.perf_counter() - t0) * 1000
    return ItemResult(
        item.id,
        item.type,
        item.query,
        score_hits(hits, item.relevant),
        latency,
        expected,
        returned=[_hit_summary(h, item.relevant) for h in hits[:10]],
    )


def worst(results: Sequence[ItemResult], n: int) -> list[ItemResult]:
    """Lowest recall@10 first; MRR then nDCG break ties so total misses sort before near-misses."""
    return sorted(results, key=lambda r: (r.metrics["recall@10"], r.metrics["mrr@10"], r.metrics["ndcg@10"]))[:n]


def build_report(results: Sequence[ItemResult], n_worst: int = 10) -> dict[str, Any]:
    latencies = [r.latency_ms for r in results]
    by_type = {
        t: {"n": len(rs), **mean_metrics(rs)}
        for t in TYPES
        if (rs := [r for r in results if r.type == t])
    }
    return {
        "n": len(results),
        "errors": sum(r.error is not None for r in results),
        "overall": mean_metrics(results),
        "latency_ms": {"p50": percentile(latencies, 50), "p95": percentile(latencies, 95)},
        "by_type": by_type,
        "worst": [asdict(r) for r in worst(results, n_worst)],
        "items": [asdict(r) for r in results],
    }


def run_eval(
    items: Sequence[GoldenItem], search_fn: SearchFn, k: int = 10, rerank: bool = True, n_worst: int = 10
) -> dict[str, Any]:
    results = [evaluate_item(item, search_fn, k, rerank) for item in items]
    return build_report(results, n_worst)


# ---------------------------------------------------------------- output


def format_table(report: dict[str, Any]) -> str:
    cols = ["recall@5", "recall@10", "mrr@10", "ndcg@10"]
    lines = [f"{'type':<10}{'n':>4}" + "".join(f"{c:>11}" for c in cols)]
    rows = [(t, m) for t, m in report["by_type"].items()] + [("ALL", {"n": report["n"], **report["overall"]})]
    for name, m in rows:
        lines.append(f"{name:<10}{m['n']:>4}" + "".join(f"{m.get(c, 0.0):>11.3f}" for c in cols))
    lat = report["latency_ms"]
    lines.append(f"latency ms  p50={lat['p50']:.0f}  p95={lat['p95']:.0f}   errors={report['errors']}")
    lines.append("")
    lines.append("worst queries:")
    for w in report["worst"]:
        m = w["metrics"]
        lines.append(f"  {w['id']:<9} R@10={m['recall@10']:.2f} MRR={m['mrr@10']:.2f}  {w['query'][:70]}")
        if w["error"]:
            lines.append(f"            error: {w['error'][:100]}")
        want = ", ".join(f"{e['firm_id']} p{e['pages']}" for e in w["expected"][:4])
        lines.append(f"            want: {want}")
        for h in w["returned"][:3]:
            lines.append(f"            got:  {h['firm_id']} {h['firm'][:24]:<24} pp{h['pages'][0]}-{h['pages'][1]}")
    return "\n".join(lines)


def write_report(report: dict[str, Any], meta: dict[str, Any], out_dir: Path = RESULTS_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{meta['run_at']}.json"
    path.write_text(json.dumps({"meta": meta, **report}, indent=2, ensure_ascii=False))
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", type=int, default=10, help="results requested per query (default 10)")
    ap.add_argument("--no-rerank", action="store_true", help="skip the cross-encoder reranker")
    ap.add_argument("--type", choices=TYPES, help="evaluate one query type only")
    ap.add_argument("--golden", type=Path, default=GOLDEN_PATH)
    ap.add_argument("--worst", type=int, default=10, help="how many failing queries to list")
    ap.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = ap.parse_args(argv)

    # Imported here so this module (and its tests) work before search.py exists,
    # and so --help doesn't pay for loading the embedding model.
    from esg_rag.search import search

    items = load_golden(args.golden)
    if args.type:
        items = [i for i in items if i.type == args.type]
    report = run_eval(items, search, k=args.k, rerank=not args.no_rerank, n_worst=args.worst)
    meta = {
        "run_at": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "k": args.k,
        "rerank": not args.no_rerank,
        "type": args.type,
        "golden": str(args.golden),
        # Ties a result file to the exact golden set it was scored against.
        "golden_sha256": hashlib.sha256(args.golden.read_bytes()).hexdigest()[:16],
    }
    path = write_report(report, meta, args.out_dir)
    print(format_table(report))
    print(f"\nwrote {path}")
    return 1 if report["errors"] == report["n"] else 0


if __name__ == "__main__":
    sys.exit(main())
