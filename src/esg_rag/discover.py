"""Find FY2024/FY2025 sustainability report URLs with the Exa search API.

    python -m esg_rag.discover --year 2024 --dry-run       # score cached responses only; no API calls, no writes
    python -m esg_rag.discover --year 2024 --limit 20      # spend at most 20 searches
    python -m esg_rag.discover --year 2024 --yes           # every firm without a cached response
    python -m esg_rag.discover --year 2025                 # reuses 2024's cache: only new firms cost a search

Needs EXA_API_KEY in the environment or .env (not for --dry-run), and the
year's CIK firms from `python -m esg_rag.constituents --year N`.

Budget: one search per firm covers both report years. The query names both
years and results are split by the year each report covers, so ~1,500
searches serve FY2024 and FY2025. "instant" searches with <= 10 results and
no page contents cost $4 per 1,000 (about $6 for the S&P 1500; Exa's free
tier is $10/month); "auto" costs $7 per 1,000. --max-dollars stops the run
at a spend cap, and more than CONFIRM_ABOVE searches need --yes.

Every raw response is cached as data/discovery/exa/<firm_id>.json, so
re-runs and re-scoring never spend credits again (--refresh does). Each
result is scored by pure functions: URL host vs the firm's name, report-type
words, the year in the title/URL, and PDF vs HTML page. Report PDFs go to
`candidates` (source exa_<YYYYMM> of the search, title + evidence JSON),
under the fiscal year the report likely covers: a "2025 Sustainability
Report" usually covers 2024, so an unconfirmed label year L goes under L-1
(or L when the firm has no L-1 row) and verify re-dates it from the text. ESG hub pages go
to `firm_pages` for a later crawler. Then probe -> fetch -> verify -> chunk
-> index run as for FY2023.
"""

import argparse
import json
import re
import sqlite3
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

import httpx

from esg_rag.config import DATA_DIR, MANIFEST_PATH
from esg_rag.constituents import clean_holding_name, env_value
from esg_rag.manifest import connect
from esg_rag.verify import (
    ESG_PAGE,
    ESG_REPORT_RE,
    FISCAL_RE,
    HOST_SUFFIXES,
    NameModel,
    cover_label_year,
    generic_tokens,
    host_evidence,
    host_labels,
    is_cdn,
    name_mentions,
    name_model,
    path_match,
    text_stats,
)

EXA_URL = "https://api.exa.ai/search"
EXA_KEY_ENV = "EXA_API_KEY"
QUERY_ENV = "ESG_RAG_EXA_QUERY"
# Placeholders: {name}, {ticker}, {years}. Both report years in one query.
DEFAULT_QUERY = "{name} sustainability report {years} pdf"
TARGET_YEARS = (2024, 2025)
SEARCH_TYPE = "instant"
NUM_RESULTS = 10  # the base price includes 10 results; each extra costs
PRICE_PER_SEARCH = {"instant": 0.004, "fast": 0.007, "auto": 0.007}  # USD, exa.ai/pricing
MAX_DOLLARS = 9.0
CONFIRM_ABOVE = 50
REQUEST_GAP = 0.3  # seconds between searches
ATTEMPTS = 4
CACHE_DIR = DATA_DIR / "discovery" / "exa"
# Never a firm's own report: filings, encyclopedias, social and market-data sites.
EXCLUDE_DOMAINS = [
    "sec.gov", "wikipedia.org", "linkedin.com", "facebook.com", "x.com", "twitter.com", "youtube.com",
    "instagram.com", "glassdoor.com", "indeed.com", "reddit.com", "bloomberg.com", "reuters.com",
    "marketscreener.com", "zacks.com", "seekingalpha.com", "fool.com", "yahoo.com", "macrotrends.net",
    "stocktitan.net", "globenewswire.com", "businesswire.com", "prnewswire.com",
]
BLOCKED_HOSTS = tuple(EXCLUDE_DOMAINS) + ("scribd.com", "dokumen.pub", "pdfcoffee.com", "studocu.com")
# Archives that host many firms' real reports: no host evidence either way.
AGGREGATOR_HOSTS = ("responsibilityreports.com", "annualreports.com", "sustainability-reports.com", "csrwire.com")
NEGATIVE_TYPE_RE = re.compile(
    r"press release|news ?release|\b10-?k\b|form 10|proxy statement|\bdef ?14a\b|earnings|quarterly results|"
    r"investor (day|presentation)|\bwebinar\b|\bpodcast\b|\bcareers?\b|\bjobs?\b|job posting",
    re.I,
)
SUPPLEMENT_RE = re.compile(r"\b(gri|sasb|tcfd|issb)\b|data (sheet|supplement|table)|fact ?sheet|esg data|performance data|\bcdp\b", re.I)
ANNUAL_RE = re.compile(r"\bannual report\b|integrated report", re.I)
# Hub pages are often titled with one word ("Environment - Apple", "Impact").
HUB_RE = re.compile(r"environment|\bimpact\b|corporate responsibility|\bpurpose\b", re.I)


# ---------------------------------------------------------------- query


def query_name(name: str) -> str:
    """"PROCTER & GAMBLE Co" -> "Procter & Gamble"; SEC titles carry legal forms and state tags."""
    n = re.sub(r"\s*/[A-Z]{2,3}/?\s*$", "", clean_holding_name(name))
    while True:
        m = re.sub(r"[\s,]+(inc|corp|corporation|co|company|ltd|limited|plc|n\.?v|s\.?a|llc|l\.?p|holdings?)\.?$", "", n, flags=re.I)
        if m == n:
            break
        n = m
    n = n.strip(" ,.")
    return n.title() if n.isupper() and len(n) > 4 else n


def build_query(template: str, name: str, ticker: str | None, years: tuple[int, ...]) -> str:
    return re.sub(r"\s+", " ", template.format(name=query_name(name), ticker=ticker or "", years=" ".join(map(str, years)))).strip()


def request_body(query: str, search_type: str = SEARCH_TYPE, start_published: str | None = None) -> dict[str, Any]:
    body: dict[str, Any] = {
        "query": query,
        "type": search_type,
        "numResults": NUM_RESULTS,
        "userLocation": "US",
        "excludeDomains": EXCLUDE_DOMAINS,
    }
    if start_published:
        body["startPublishedDate"] = start_published
    return body


# ---------------------------------------------------------------- scoring (pure)


def url_words(url: str) -> str:
    """Path as words: "/files/2024-Sustainability_Report.pdf" -> "files 2024 Sustainability Report pdf"."""
    return re.sub(r"[^A-Za-z0-9&]+", " ", unquote(urlsplit(url).path)).strip()


def is_pdf_result(url: str, title: str) -> bool:
    path = unquote(urlsplit(url).path).lower()
    return path.endswith(".pdf") or ".pdf/" in path or "/pdf/" in path or title.strip().lower().endswith(("[pdf]", ".pdf"))


def _host_in(url: str, hosts: tuple[str, ...]) -> bool:
    host = (urlsplit(url).hostname or "").lower()
    return any(host == h or host.endswith("." + h) for h in hosts)


def host_points(url: str, model: NameModel) -> tuple[int, str]:
    """3/2/1: the firm's own domain, as verify scores it. 0: a CDN or report
    archive (says nothing). -1: someone else's site. -5: never a report source."""
    if _host_in(url, BLOCKED_HOSTS):
        return -5, "blocked host"
    pts, _ = host_evidence(url, model)
    if pts:
        return pts, {3: "own domain", 2: "domain starts with name", 1: "domain contains name"}[pts]
    if _host_in(url, AGGREGATOR_HOSTS):
        return 0, "report archive"
    if is_cdn(url):
        return 0, "CDN"
    return -1, "unrelated host"


def domain_stems(model: NameModel) -> set[str]:
    """Spellings of a firm's name a domain label would use: "apple", "applehospitality"."""
    stems = {"".join(model.core[:k]).lower() for k in range(1, len(model.core) + 1)}
    stems.add("".join(model.distinctive).lower())
    return {s for s in stems if len(s) >= 4}


def stem_index(models: dict[str, NameModel]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = defaultdict(set)
    for firm_id, m in models.items():
        for stem in domain_stems(m):
            out[stem].add(firm_id)
    return out


def domain_owner(url: str, firm_id: str, model: NameModel, index: dict[str, set[str]]) -> str | None:
    """Another universe firm whose name is a host label that ours only starts
    with: applehospitality.com is Apple Hospitality REIT's, not Apple's."""
    bases = set()
    for label in host_labels(url):
        bases.add(label)
        bases |= {label[: -len(sfx)] for sfx in HOST_SUFFIXES if label.endswith(sfx) and len(label) > len(sfx)}
    if bases & domain_stems(model):
        return None
    others = sorted({fid for b in bases for fid in index.get(b, ())} - {firm_id})
    return others[0] if others else None


def names_firm(title: str, url: str, model: NameModel, ticker: str | None = None) -> bool:
    """The firm is named in the title or URL path (or its ticker is a path word, as archives file reports)."""
    if title and name_mentions(text_stats(title), model)[0] > 0:
        return True
    if path_match(url, model):
        return True
    return bool(ticker and len(ticker) >= 2 and ticker.upper() in url_words(url).upper().split())


def report_type(title: str, url: str) -> tuple[int, str]:
    """Points for what the title and URL say the document is."""
    text = f"{title} {url_words(url)}"
    if NEGATIVE_TYPE_RE.search(text):
        return -3, "press release, filing or other non-report"
    if ESG_REPORT_RE.search(text):
        if ANNUAL_RE.search(text) and not re.search(r"sustainab|\besg\b|responsib|impact|climate", text, re.I):
            return 0, "annual report"
        return 2, "ESG report wording"
    if SUPPLEMENT_RE.search(text):
        return 2, "ESG data supplement / index"
    if ANNUAL_RE.search(text):
        return -1, "annual report"
    if ESG_PAGE.search(text) or HUB_RE.search(text):
        return 1, "ESG wording"
    return 0, "no report wording"


@dataclass(frozen=True)
class YearGuess:
    years: tuple[int, ...]  # fiscal years the report may cover, likeliest first
    confident: bool
    reason: str


def published_year(published: str | None) -> int | None:
    m = re.match(r"(\d{4})-\d{2}", published or "")
    return int(m.group(1)) if m else None


def covered_years(title: str, url: str, published: str | None, max_year: int) -> YearGuess:
    """Which fiscal year's data a result covers, from its title, URL and date.

    Explicit fiscal years ("FY2024", "fiscal 2024") and ranges ("2024-25",
    which verify counts as 2024) are trusted. A label year L ("2025 Impact
    Report") usually names the publication year and covers L-1, sometimes L;
    a publication date after L settles it as L. Years after max_year are
    targets ("2030 goals"), not report years."""
    filename = unquote(urlsplit(url).path).rsplit("/", 1)[-1]
    texts = [("title", title), ("file name", re.sub(r"[_\-+.]", " ", filename)), ("URL", url_words(url))]
    pub = published_year(published)
    for where, text in texts[:2]:
        fy = [int(y) if len(y) == 4 else 2000 + int(y) for y in (m.group(1) for m in FISCAL_RE.finditer(text))]
        fy = [y for y in fy if y <= max_year]
        if fy:
            y = Counter(fy).most_common(1)[0][0]
            return YearGuess((y,), True, f"FY{y} in {where}")
    for where, text in texts:
        label, kind = cover_label_year(text)
        if label is None or label > max_year:
            continue
        if kind == "range":
            return YearGuess((label,), True, f"{label} range in {where}")
        if pub and pub > label:
            return YearGuess((label,), True, f"{label} {kind} in {where}, published {pub}")
        return YearGuess((label - 1, label), False, f"{label} {kind} in {where}: covers {label - 1} or {label}")
    if pub:
        return YearGuess((pub - 1,), False, f"no year; published {pub}")
    return YearGuess((), False, "no year")


@dataclass(frozen=True)
class Scored:
    url: str
    title: str
    published: str | None
    rank: int
    kind: str  # pdf | page
    host: int
    host_why: str
    named: bool
    type_points: int
    type_why: str
    year: YearGuess
    score: int
    decision: str  # candidate | page | skip
    why: str


def score_result(
    result: dict[str, Any], rank: int, model: NameModel, ticker: str | None = None, owner: str | None = None
) -> Scored:
    """Pure: score one Exa result for one firm and decide what to keep.
    `owner` is another universe firm whose own domain this is (domain_owner)."""
    url = result.get("url") or ""
    title = (result.get("title") or "").strip()
    published = result.get("publishedDate")
    kind = "pdf" if is_pdf_result(url, title) else "page"
    host, host_why = host_points(url, model)
    if owner and host < 3:
        host, host_why = -1, f"domain belongs to {owner}"
    named = names_firm(title, url, model, ticker)
    tpts, twhy = report_type(title, url)
    year = covered_years(title, url, published, datetime.now(timezone.utc).year)
    score = host + tpts + (2 if kind == "pdf" else 0) + (1 if named else 0) + (1 if year.confident else 0)

    identified = host >= 2 or (host >= 0 and named)
    if host <= -5:
        decision, why = "skip", host_why
    elif tpts < 0:
        decision, why = "skip", twhy
    elif not identified:
        decision, why = "skip", "firm not evidenced by host or title"
    elif kind == "pdf" and (tpts >= 1 or host >= 2):
        decision, why = "candidate", "report PDF"
    elif kind == "page" and (tpts >= 1 or _host_in(url, AGGREGATOR_HOSTS)):
        decision, why = "page", "ESG hub page"
    else:
        decision, why = "skip", "no report wording"
    return Scored(url, title, published, rank, kind, host, host_why, named, tpts, twhy, year, score, decision, why)


def assign_years(s: Scored, firm_years: set[int], run_year: int) -> list[int]:
    """The one fiscal year to write a candidate row under: the likeliest
    covered year the firm has a universe row for. verify re-dates a report
    from its text and derives a row for the year it really covers, so one row
    per URL is enough; two would also clash in verify.write_verdicts, which
    deletes other-year rows of a candidate URL. An undated report on the
    firm's own site goes under the run's year."""
    if s.year.years:
        return [y for y in s.year.years if y in firm_years][:1]
    if s.host >= 2 and run_year in firm_years:
        return [run_year]
    return []


def evidence(s: Scored, raw: dict[str, Any]) -> str:
    d = asdict(s)
    d["year"] = asdict(s.year)
    d["raw"] = {k: raw.get(k) for k in ("id", "title", "url", "publishedDate", "author", "score")}
    return json.dumps(d)


def source_tag(fetched_at: str) -> str:
    """exa_<YYYYMM> of when the search ran, so the row says how fresh it is."""
    return "exa_" + fetched_at[:7].replace("-", "")


# ---------------------------------------------------------------- cache + network (thin)


def cache_path(cache_dir: Path, firm_id: str) -> Path:
    return cache_dir / f"{firm_id}.json"


def load_cached(cache_dir: Path, firm_id: str) -> dict[str, Any] | None:
    p = cache_path(cache_dir, firm_id)
    return json.loads(p.read_text()) if p.exists() else None


class ExaError(SystemExit):
    pass


def exa_search(client: httpx.Client, body: dict[str, Any]) -> dict[str, Any]:
    for attempt in range(ATTEMPTS):
        try:
            resp = client.post(EXA_URL, json=body)
        except httpx.HTTPError as e:
            if attempt == ATTEMPTS - 1:
                raise
            print(f"  {type(e).__name__}; retrying")
            time.sleep(2 * 2**attempt)
            continue
        if resp.status_code == 401:
            raise ExaError(f"Exa rejected the API key (401): check {EXA_KEY_ENV}")
        if resp.status_code == 402:
            raise ExaError("Exa: out of credits (402). Cached responses are kept; re-run after the monthly reset.")
        if resp.status_code in (429, 500, 502, 503) and attempt < ATTEMPTS - 1:
            time.sleep(3 * 2**attempt)
            continue
        if resp.status_code == 400:
            raise ExaError(f"Exa rejected the request (400): {resp.text[:300]}")
        resp.raise_for_status()
        return resp.json()
    raise RuntimeError("unreachable")


# ---------------------------------------------------------------- storage


def write_firm(conn: sqlite3.Connection, firm_id: str, source: str, kept: list[tuple[Scored, list[int], str]], pages: list[tuple[Scored, str]]) -> None:
    """Upsert this firm's discovery rows. A re-score refreshes evidence and
    drops its earlier rows that no longer qualify, unless a later stage has
    already touched them."""
    now = datetime.now(timezone.utc).isoformat()
    keep = {(y, s.url) for s, years, _ in kept for y in years}
    with conn:
        for s, years, ev in kept:
            for y in years:
                conn.execute(
                    """INSERT INTO candidates (firm_id, fiscal_year, url, source, title, evidence) VALUES (?, ?, ?, ?, ?, ?)
                       ON CONFLICT (firm_id, fiscal_year, url) DO UPDATE SET title = excluded.title, evidence = excluded.evidence
                       WHERE candidates.source LIKE 'exa%'""",
                    (firm_id, y, s.url, source, s.title, ev),
                )
        for r in conn.execute(
            "SELECT id, fiscal_year, url FROM candidates WHERE firm_id = ? AND source LIKE 'exa%' AND status = 'new' AND fetch_status IS NULL",
            (firm_id,),
        ).fetchall():
            if (r["fiscal_year"], r["url"]) not in keep:
                conn.execute("DELETE FROM candidates WHERE id = ?", (r["id"],))
        for s, ev in pages:
            conn.execute(
                """INSERT INTO firm_pages (firm_id, url, title, source, score, evidence, found_at) VALUES (?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT (firm_id, url) DO UPDATE SET title = excluded.title, score = excluded.score, evidence = excluded.evidence""",
                (firm_id, s.url, s.title, source, s.score, ev, now),
            )


# ---------------------------------------------------------------- main


@dataclass
class Plan:
    firm_id: str
    name: str
    ticker: str | None
    cached: dict[str, Any] | None


def plan(conn: sqlite3.Connection, year: int, cache_dir: Path) -> list[Plan]:
    rows = conn.execute(
        """SELECT f.firm_id, f.name, i.ticker FROM firms f
           LEFT JOIN firm_identifiers i USING (firm_id, fiscal_year)
           WHERE f.fiscal_year = ? AND f.firm_id LIKE 'cik%' ORDER BY f.firm_id""",
        (year,),
    ).fetchall()
    return [Plan(r["firm_id"], r["name"], r["ticker"], load_cached(cache_dir, r["firm_id"])) for r in rows]


def run(
    conn: sqlite3.Connection,
    year: int,
    *,
    cache_dir: Path = CACHE_DIR,
    dry_run: bool = False,
    limit: int | None = None,
    template: str = DEFAULT_QUERY,
    search_type: str = SEARCH_TYPE,
    years: tuple[int, ...] = TARGET_YEARS,
    start_published: str | None = None,
    max_dollars: float = MAX_DOLLARS,
    refresh: bool = False,
    yes: bool = False,
    api_key: str | None = None,
) -> Counter:
    firms = plan(conn, year, cache_dir)
    if not firms:
        raise SystemExit(f"No CIK firms for FY{year}: run `python -m esg_rag.constituents --year {year}` first")
    if "{name}" not in template:
        raise SystemExit("The query template needs a {name} placeholder")
    generic = generic_tokens([f.name for f in firms])
    models = {f.firm_id: name_model(f.name, generic) for f in firms}
    stems = stem_index(models)
    firm_years: dict[str, set[int]] = defaultdict(set)
    for r in conn.execute(
        f"SELECT firm_id, fiscal_year FROM firms WHERE firm_id LIKE 'cik%' AND fiscal_year IN ({','.join('?' * len(years))})", years
    ):
        firm_years[r[0]].add(r[1])

    todo = [f for f in firms if refresh or f.cached is None]
    budget = len(todo) if limit is None else min(limit, len(todo))
    price = PRICE_PER_SEARCH.get(search_type, 0.007)
    print(f"FY{year}: {len(firms)} firms, {len(firms) - len(todo)} cached, {len(todo)} need a search")
    client: httpx.Client | None = None
    if not dry_run and budget:
        est = budget * price
        if budget > CONFIRM_ABOVE and not yes:
            raise SystemExit(f"Would run {budget} '{search_type}' searches (about ${est:.2f}). Re-run with --yes, or use --limit.")
        if not api_key:
            raise SystemExit(f"{EXA_KEY_ENV} is not set (environment or .env); nothing was searched. --dry-run scores cached responses only.")
        print(f"Searching for {budget} firms (about ${est:.2f}, cap ${max_dollars:.2f})")
        cache_dir.mkdir(parents=True, exist_ok=True)
        client = httpx.Client(headers={"x-api-key": api_key, "Content-Type": "application/json"}, timeout=60.0)

    stats: Counter = Counter()
    spent = 0.0
    searched = 0
    try:
        for f in firms:
            cached = f.cached
            if (refresh or cached is None) and client is not None and searched < budget and spent + price > max_dollars:
                print(f"Stopping searches: spend cap ${max_dollars:.2f} reached")
                client.close()
                client = None
            if (refresh or cached is None) and client is not None and searched < budget:
                body = request_body(build_query(template, f.name, f.ticker, years), search_type, start_published)
                time.sleep(REQUEST_GAP)
                response = exa_search(client, body)
                searched += 1
                spent += float((response.get("costDollars") or {}).get("total") or price)
                cached = {
                    "firm_id": f.firm_id, "name": f.name, "request": body, "response": response,
                    "fetched_at": datetime.now(timezone.utc).isoformat(),
                }
                cache_path(cache_dir, f.firm_id).write_text(json.dumps(cached))
                if searched % 50 == 0:
                    print(f"  {searched}/{budget} searches, ${spent:.2f}", flush=True)
            if cached is None:
                stats["not searched"] += 1
                continue

            model = models[f.firm_id]
            kept: list[tuple[Scored, list[int], str]] = []
            pages: list[tuple[Scored, str]] = []
            for rank, raw in enumerate(cached["response"].get("results") or []):
                s = score_result(raw, rank, model, f.ticker, domain_owner(raw.get("url") or "", f.firm_id, model, stems))
                stats[s.decision] += 1
                if s.decision == "candidate":
                    ys = assign_years(s, firm_years[f.firm_id], year)
                    if ys:
                        kept.append((s, ys, evidence(s, raw)))
                        stats.update(f"FY{y}" for y in ys)
                    else:
                        stats["candidate outside target years"] += 1
                elif s.decision == "page":
                    pages.append((s, evidence(s, raw)))
                if dry_run and s.decision != "skip":
                    print(f"  {f.firm_id} {s.decision:9} {s.score:+d} {s.year.reason:45.45} {s.url}")
            stats["firms with a candidate"] += bool(kept)
            if not dry_run:
                write_firm(conn, f.firm_id, source_tag(cached["fetched_at"]), kept, pages)
    finally:
        if client:
            client.close()
    print(f"searches this run: {searched} (${spent:.2f})")
    print(", ".join(f"{k} {v}" for k, v in sorted(stats.items())))
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--year", type=int, required=True, help="fiscal year whose firms to search for")
    parser.add_argument("--limit", type=int, help="at most this many new searches")
    parser.add_argument("--dry-run", action="store_true", help="score cached responses only; no API calls, no writes")
    parser.add_argument("--yes", action="store_true", help=f"allow more than {CONFIRM_ABOVE} searches")
    parser.add_argument("--refresh", action="store_true", help="search again even when a response is cached")
    parser.add_argument("--query-template", default=None, help=f"default: ${QUERY_ENV} or {DEFAULT_QUERY!r}")
    parser.add_argument("--type", default=SEARCH_TYPE, choices=sorted(PRICE_PER_SEARCH), help="Exa search type")
    parser.add_argument("--years", default=",".join(map(str, TARGET_YEARS)), help="report years searched and kept")
    parser.add_argument("--start-published", help="Exa startPublishedDate filter, e.g. 2025-01-01 (drops undated pages)")
    parser.add_argument("--max-dollars", type=float, default=MAX_DOLLARS)
    args = parser.parse_args()

    conn = connect(MANIFEST_PATH)
    conn.execute("PRAGMA busy_timeout = 30000")
    run(
        conn,
        args.year,
        dry_run=args.dry_run,
        limit=args.limit,
        template=args.query_template or env_value(QUERY_ENV) or DEFAULT_QUERY,
        search_type=args.type,
        years=tuple(int(y) for y in args.years.split(",")),
        start_published=args.start_published,
        max_dollars=args.max_dollars,
        refresh=args.refresh,
        yes=args.yes,
        api_key=None if args.dry_run else env_value(EXA_KEY_ENV),
    )


if __name__ == "__main__":
    main()
