"""S&P 1500 constituents for FY2024+ from SEC N-PORT holdings of the iShares core ETFs.

    python -m esg_rag.constituents --year 2024
    python -m esg_rag.constituents --year 2025 --wikipedia   # also cross-check Wikipedia's dated lists
    python -m esg_rag.constituents --year 2024 --offline     # rebuild from cached SEC files only
    python -m esg_rag.constituents --link-only               # just re-link GVKEY firms to CIK firms

Needs ESG_RAG_SEC_USER_AGENT="Your Name you@example.com" in the environment or
in .env: SEC rejects requests without a contact (and asks for at most 10/s).

IVV holds the S&P 500, IJH the MidCap 400 and IJR the SmallCap 600. Each fund
files N-PORT quarterly and only a fiscal quarter's last month is public, so the
snapshot is the public report period nearest the fiscal-year end (Dec 31) on
or before it; `constituent_sources` records which period was used. Common
stock positions (assetCat EC) are kept and keyed on SEC CIK: ticker ->
company_tickers.json, else an unambiguous name match. Unmapped holdings stay
in `constituents` with cik NULL and are listed at the end of a run.

Writes, all idempotent: `firms` (firm_id = 'cik' + 10-digit CIK, sp_index
SP/MD/SM), `firm_identifiers`, `constituents`, `constituent_sources`, and
`firm_links` (legacy GVKEY firm_ids linked to CIK firm_ids by name; offline).
Raw SEC responses are cached under data/constituents/, so a re-run makes no
requests unless --refresh is given. FY2022/FY2023 rows are never touched.
"""

import argparse
import json
import os
import re
import sqlite3
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlencode

import httpx

from esg_rag.config import DATA_DIR, MANIFEST_PATH, PROJECT_ROOT
from esg_rag.manifest import connect
from esg_rag.verify import core_tokens

SEC_UA_ENV = "ESG_RAG_SEC_USER_AGENT"
FUNDS = {"SP": "IVV", "MD": "IJH", "SM": "IJR"}  # sp_index -> iShares core ETF
INDEX_RANK = {"SP": 0, "MD": 1, "SM": 2}  # tie-break when a firm shows up in two snapshots
COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
FUND_TICKERS_URL = "https://www.sec.gov/files/company_tickers_mf.json"
BROWSE_URL = "https://www.sec.gov/cgi-bin/browse-edgar"
SEC_DELAY = 0.15  # seconds between requests: well under SEC's 10/s
ATTEMPTS = 4
CACHE_DIR = DATA_DIR / "constituents"
LEGACY_LINK_YEAR = 2023  # the legacy (GVKEY) universe that firm_links maps from
WIKI_API = "https://en.wikipedia.org/w/api.php"
WIKI_PAGES = {"SP": "List of S&P 500 companies", "MD": "List of S&P 400 companies", "SM": "List of S&P 600 companies"}


# ---------------------------------------------------------------- environment


def parse_env_file(text: str) -> dict[str, str]:
    """KEY=VALUE lines of a .env file; comments, blank lines and `export ` are allowed."""
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.removeprefix("export ").split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        else:
            value = value.split(" #", 1)[0].strip()
        out[key.strip()] = value
    return out


def env_value(name: str, env_file: Path = PROJECT_ROOT / ".env") -> str | None:
    """The environment wins over .env, so a one-off `X=... python -m ...` works."""
    if os.environ.get(name):
        return os.environ[name]
    if env_file.is_file():
        return parse_env_file(env_file.read_text()).get(name) or None
    return None


def check_sec_user_agent(value: str | None) -> str:
    """SEC's fair-access policy wants "Name email"; refuse to send anything else."""
    if not value or not re.search(r"\S+\s+\S+@\S+\.\w+", value):
        raise SystemExit(
            f'{SEC_UA_ENV} is not set to "Your Name you@example.com" (in the environment or .env). '
            "SEC blocks requests without a real contact, so nothing was fetched."
        )
    return value.strip()


# ---------------------------------------------------------------- pure parsing


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _child(el: ET.Element, name: str) -> ET.Element | None:
    return next((c for c in el if _local(c.tag) == name), None)


def _text(el: ET.Element | None, name: str) -> str | None:
    c = _child(el, name) if el is not None else None
    value = (c.text or "").strip() if c is not None else ""
    return value or None


def clean_id(value: str | None) -> str | None:
    """N-PORT writes "N/A" or zeros where an identifier does not exist."""
    v = (value or "").strip().upper()
    return None if not v or v in {"N/A", "NA", "NONE"} or set(v) == {"0"} else v


def normalize_ticker(value: str | None) -> str | None:
    """Fund tickers come as "WCC US", "BRK/B" or "BRK.B"; SEC's map says "BRK-B"."""
    v = clean_id(value)
    if not v:
        return None
    v = v.split()[0]
    return re.sub(r"[./ ]", "-", v)


def ticker_map(company_tickers: dict[str, Any]) -> dict[str, tuple[int, str]]:
    """company_tickers.json -> {ticker: (cik, title)}."""
    return {
        normalize_ticker(r["ticker"]): (int(r["cik_str"]), r["title"])
        for r in company_tickers.values()
        if normalize_ticker(r.get("ticker"))
    }


def fund_series(company_tickers_mf: dict[str, Any], symbol: str) -> tuple[int, str] | None:
    """company_tickers_mf.json -> (registrant CIK, series id) for a fund ticker."""
    fields = company_tickers_mf["fields"]
    for row in company_tickers_mf["data"]:
        r = dict(zip(fields, row))
        if str(r["symbol"]).upper() == symbol.upper():
            return int(r["cik"]), r["seriesId"]
    return None


@dataclass(frozen=True)
class Filing:
    accession: str
    filing_date: str  # YYYY-MM-DD
    form: str
    href: str  # the filing index page
    report_date: str | None = None  # only when the feed carries it

    @property
    def primary_doc_url(self) -> str:
        return self.href.rsplit("/", 1)[0] + "/primary_doc.xml"


def parse_filing_feed(xml: bytes | str) -> list[Filing]:
    """EDGAR browse-edgar Atom feed -> N-PORT filings (amendments included)."""
    root = ET.fromstring(xml)
    out = []
    for entry in (e for e in root.iter() if _local(e.tag) == "entry"):
        content = _child(entry, "content")
        if content is None:
            continue
        form = _text(content, "filing-type") or ""
        acc, filed, href = _text(content, "accession-number"), _text(content, "filing-date"), _text(content, "filing-href")
        if form.startswith("NPORT-P") and acc and filed and href:
            out.append(Filing(acc, filed, form, href, _text(content, "report-date")))
    return out


@dataclass(frozen=True)
class Holding:
    name: str
    title: str | None
    cusip: str | None
    isin: str | None
    ticker: str | None
    lei: str | None
    asset_cat: str | None
    issuer_cat: str | None
    value_usd: float | None


@dataclass
class NportReport:
    series_id: str | None
    series_name: str | None
    period: str | None  # repPdDate: the month the holdings are as of
    holdings: list[Holding] = field(default_factory=list)


def parse_nport(xml: bytes | str) -> NportReport:
    """N-PORT primary_doc.xml -> report period and Part C holdings."""
    root = ET.fromstring(xml)
    gen = next((e for e in root.iter() if _local(e.tag) == "genInfo"), None)
    report = NportReport(_text(gen, "seriesId"), _text(gen, "seriesName"), _text(gen, "repPdDate"))
    for sec in (e for e in root.iter() if _local(e.tag) == "invstOrSec"):
        ids = _child(sec, "identifiers")
        isin = ticker = None
        if ids is not None:
            for c in ids:
                if _local(c.tag) == "isin":
                    isin = clean_id(c.get("value"))
                elif _local(c.tag) == "ticker":
                    ticker = normalize_ticker(c.get("value"))
        value = _text(sec, "valUSD")
        report.holdings.append(
            Holding(
                name=_text(sec, "name") or _text(sec, "title") or "",
                title=_text(sec, "title"),
                cusip=clean_id(_text(sec, "cusip")),
                isin=isin,
                ticker=ticker,
                lei=clean_id(_text(sec, "lei")),
                asset_cat=_text(sec, "assetCat"),
                issuer_cat=_text(sec, "issuerCat"),
                value_usd=float(value) if value and re.fullmatch(r"-?[\d.]+(E-?\d+)?", value, re.I) else None,
            )
        )
    return report


def is_common_stock(h: Holding) -> bool:
    """Equity-common positions; drops cash sweeps (registered funds), futures and lending collateral."""
    return h.asset_cat == "EC" and h.issuer_cat != "RF" and bool(h.name)


def pick_period(reports: Iterable[tuple[Filing, str]], year: int) -> tuple[Filing, str] | None:
    """The (filing, period) whose report period is nearest Dec 31 of `year` on
    or before it; among filings for that period, the latest filed (an amendment)."""
    end = date(year, 12, 31).isoformat()
    eligible = [(f, p) for f, p in reports if p and p <= end]
    return max(eligible, key=lambda fp: (fp[1], fp[0].filing_date), default=None)


# ---------------------------------------------------------------- names


def clean_holding_name(name: str) -> str:
    """Drop share-class and security-type tails: "ALPHABET INC-CL A", "News Corp Class B", "Foo Inc COM"."""
    n = re.sub(r"\s+", " ", name).strip()
    n = re.sub(r"[\s,-]+(?:CLASS|CL|SER(?:IES)?)\.?\s+[A-Z]\b.*$", "", n, flags=re.I)
    n = re.sub(r"[\s,-]+(?:COMMON STOCK|COMMON SHARES|COM|ORD SHS?|REIT)$", "", n, flags=re.I)
    return n.strip(" ,-")


def name_key(name: str) -> tuple[str, ...]:
    """Canonical name tokens, as verify normalizes them (INTL -> INTERNATIONAL, no legal forms).

    Apostrophes are deleted before tokenizing so "McDonald's" keys like SEC's
    "MCDONALDS", and SEC state/history tails ("KEYCORP /NEW/", "VERTEX
    PHARMACEUTICALS INC / MA") are dropped."""
    n = re.sub(r"['\u2019]", "", name)
    n = re.sub(r"\s*/.*$", "", n)
    return tuple(core_tokens(clean_holding_name(n)))


def name_index(titles: Iterable[tuple[int, str]]) -> dict[tuple[str, ...], set[int]]:
    """Keys are name tokens in order, plus (as a sorted tuple) in any order, so
    "Charles Schwab" finds SEC's "SCHWAB CHARLES CORP"."""
    out: dict[tuple[str, ...], set[int]] = defaultdict(set)
    for cik, title in titles:
        key = name_key(title)
        if key:
            out[key].add(cik)
            out[("~",) + tuple(sorted(key))].add(cik)
    return out


def map_holding(
    h: Holding,
    tickers: dict[str, tuple[int, str]],
    names: dict[tuple[str, ...], set[int]],
    figi: dict[str, str] | None = None,
) -> tuple[int | None, str | None]:
    """(cik, method): by the filing's ticker, then by a name only one SEC
    registrant has (exact order, then any order), then by the ticker OpenFIGI
    gives for the CUSIP/ISIN (renamed firms such as GE Aerospace, SLB)."""
    if h.ticker and h.ticker in tickers:
        return tickers[h.ticker][0], "ticker"
    key = name_key(h.name)
    for k, method in ((key, "name"), (("~",) + tuple(sorted(key)), "name_any_order")):
        ciks = names.get(k, set())
        if len(ciks) == 1:
            return next(iter(ciks)), method
    t = normalize_ticker((figi or {}).get(h.cusip or h.isin or ""))
    if t and t in tickers:
        return tickers[t][0], "figi"
    return None, None


OPENFIGI_URL = "https://api.openfigi.com/v3/mapping"
OPENFIGI_BATCH = 10  # jobs per request without an API key
OPENFIGI_PAUSE_S = 2.6  # keyless limit is 25 requests per minute


def figi_request(ids: list[str]) -> list[dict[str, str]]:
    """OpenFIGI mapping jobs for US listings; 12-char ids are ISINs, 9-char CUSIPs."""
    return [{"idType": "ID_ISIN" if len(i) == 12 else "ID_CUSIP", "idValue": i, "exchCode": "US"} for i in ids]


def figi_ticker(result: dict[str, Any]) -> str | None:
    """The common-stock ticker from one OpenFIGI mapping result, if any."""
    data = result.get("data") or []
    common = [d for d in data if (d.get("securityType") or "").lower() in {"common stock", "reit"}]
    for d in common or data:
        if d.get("ticker"):
            return str(d["ticker"])
    return None


def openfigi_tickers(ids: Iterable[str], cache_path: Path, offline: bool = False) -> dict[str, str]:
    """{cusip_or_isin: ticker}, via OpenFIGI's free mapping API. Cached on disk
    (misses too, as ""), so a re-run makes no requests."""
    cache: dict[str, str] = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    todo = sorted({i for i in ids if i and i not in cache})
    if todo and not offline:
        with httpx.Client(timeout=60.0) as client:
            for start in range(0, len(todo), OPENFIGI_BATCH):
                batch = todo[start : start + OPENFIGI_BATCH]
                resp = client.post(OPENFIGI_URL, json=figi_request(batch))
                resp.raise_for_status()
                for i, result in zip(batch, resp.json()):
                    cache[i] = figi_ticker(result) or ""
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(cache, indent=0, sort_keys=True))
                time.sleep(OPENFIGI_PAUSE_S)
    return {i: t for i, t in cache.items() if t}


def cik_firm_id(cik: int) -> str:
    return f"cik{cik:010d}"


@dataclass
class Member:
    """One firm of the year's universe, after merging share classes and funds."""

    firm_id: str
    cik: int
    name: str
    sp_index: str
    period: str
    ticker: str | None
    cusip: str | None
    isin: str | None
    lei: str | None
    value_usd: float


def build_members(
    snapshots: dict[str, tuple[str, list[Holding]]],
    tickers: dict[str, tuple[int, str]],
    names: dict[tuple[str, ...], set[int]],
    figi: dict[str, str] | None = None,
) -> tuple[list[Member], list[tuple[str, Holding, int | None, str | None]]]:
    """snapshots: {sp_index: (period, common-stock holdings)}. Returns the
    members (one per CIK) and every holding with its mapping, for the record.

    Share classes (GOOGL/GOOG) collapse to one CIK, keeping the larger position's
    identifiers. A firm in two snapshots (index moves between the funds' report
    dates) goes to the later snapshot, then the larger index."""
    titles = {cik: title for cik, title in tickers.values()}
    primary_ticker: dict[int, str] = {}
    for t, (cik, _) in tickers.items():
        primary_ticker.setdefault(cik, t)  # SEC lists a firm's main class first
    rows = []
    best: dict[int, Member] = {}
    for sp, (period, holdings) in snapshots.items():
        for h in holdings:
            cik, method = map_holding(h, tickers, names, figi)
            rows.append((sp, h, cik, method))
            if cik is None:
                continue
            m = Member(cik_firm_id(cik), cik, titles.get(cik) or clean_holding_name(h.name), sp, period,
                       h.ticker or primary_ticker.get(cik), h.cusip, h.isin, h.lei, h.value_usd or 0.0)
            cur = best.get(cik)
            if cur is None:
                best[cik] = m
            elif cur.sp_index == sp:
                if m.value_usd > cur.value_usd:
                    best[cik] = m
            elif (m.period, -INDEX_RANK[m.sp_index]) > (cur.period, -INDEX_RANK[cur.sp_index]):
                best[cik] = m
    return sorted(best.values(), key=lambda m: m.firm_id), rows


# ---------------------------------------------------------------- legacy links


@dataclass(frozen=True)
class Link:
    legacy_id: str
    firm_id: str
    method: str
    confidence: float
    legacy_name: str
    name: str


def link_firms(legacy: Iterable[tuple[str, str]], current: Iterable[tuple[str, str]]) -> list[Link]:
    """Pure: match legacy (GVKEY, Compustat name) to current (cik firm_id, name).

    name_exact: same canonical tokens (0.95). name_prefix: Compustat cut the
    name at ~28 chars and the current name continues it (0.8). name_fuzzy:
    token-set Jaccard >= 0.6 sharing a long token (0.7 x Jaccard). Only each
    legacy firm's best method is kept; a tie between several current firms
    splits the confidence, so ambiguous links sort last."""
    cur = [(fid, name, name_key(name)) for fid, name in current]
    by_key: dict[tuple[str, ...], list[tuple[str, str]]] = defaultdict(list)
    for fid, name, key in cur:
        by_key[key].append((fid, name))
    out = []
    for lid, lname in legacy:
        lkey = tuple(core_tokens(lname))
        if not lkey:
            continue
        matches: list[tuple[str, str]] = []
        method, conf = "", 0.0
        if by_key.get(lkey):
            matches, method, conf = list({m for m in by_key[lkey]}), "name_exact", 0.95
        elif len(lname.strip()) >= 24 and len(lkey) >= 2:
            head, last = lkey[:-1], lkey[-1]
            matches = [(fid, n) for fid, n, k in cur if len(k) >= len(lkey) and k[: len(head)] == head and k[len(head)].startswith(last)]
            method, conf = "name_prefix", 0.8
        if not matches:
            scored = []
            ls = set(lkey)
            for fid, n, k in cur:
                ks = set(k)
                inter = ls & ks
                if not inter or not any(len(t) >= 4 for t in inter):
                    continue
                j = len(inter) / len(ls | ks)
                if j >= 0.6:
                    scored.append((j, fid, n))
            if scored:
                top = max(s[0] for s in scored)
                matches = [(fid, n) for j, fid, n in scored if j == top]
                method, conf = "name_fuzzy", round(0.7 * top, 3)
        for fid, n in sorted(set(matches)):
            out.append(Link(lid, fid, method, round(conf / len(set(matches)), 3), lname, n))
    return out


# ---------------------------------------------------------------- Wikipedia cross-check (optional)


def wiki_revision(api_json: dict[str, Any]) -> tuple[int, str, str] | None:
    """MediaWiki revisions API (formatversion=2) -> (revid, timestamp, wikitext)."""
    pages = api_json.get("query", {}).get("pages", [])
    revs = pages[0].get("revisions") if pages else None
    if not revs:
        return None
    r = revs[0]
    return r["revid"], r["timestamp"], r["slots"]["main"]["content"]


_SYMBOL_TEMPLATE = re.compile(r"\{\{\s*(?:[A-Za-z]*symbol|nyse|nasdaq|nyse ?american|amex)\s*\|\s*([A-Za-z][A-Za-z.\-]{0,6})\s*\}\}", re.I)
_QUOTE_LINK = re.compile(r"X(?:NYS|NAS|ASE|NGS):([A-Z][A-Z.\-]{0,6})")


def wiki_tickers(wikitext: str) -> set[str]:
    """Tickers from the first table's first column: {{NyseSymbol|MMM}}, a quote
    link, or a bare symbol. Only the first table: later ones list changes."""
    start = wikitext.find("{|")
    end = wikitext.find("|}", start)
    table = wikitext[start:end] if start >= 0 else ""
    out = set()
    for row in table.split("|-")[1:]:
        cells = [c for c in re.split(r"\n\||\|\|", "\n" + row.strip()) if c.strip()]
        if not cells or cells[0].lstrip().startswith("!"):
            continue
        first = cells[0]
        m = _SYMBOL_TEMPLATE.search(first) or _QUOTE_LINK.search(first)
        sym = m.group(1) if m else first.strip()
        if re.fullmatch(r"[A-Za-z][A-Za-z.\-]{0,6}", sym):
            out.add(normalize_ticker(sym))
    return out


def compare_with_wiki(members: list[Member], sp: str, wiki: set[str], tickers: dict[str, tuple[int, str]]) -> dict[str, Any]:
    """Compare by CIK, since one firm may list several share-class tickers."""
    ours = {m.cik for m in members if m.sp_index == sp}
    theirs = {tickers[t][0] for t in wiki if t in tickers}
    unmapped = sorted(t for t in wiki if t not in tickers)
    names: dict[int, str] = {}
    for t, (c, _) in tickers.items():
        names.setdefault(c, t)  # the main class, listed first
    return {
        "wiki_tickers": len(wiki),
        "both": len(ours & theirs),
        "only_nport": sorted(names.get(c, str(c)) for c in ours - theirs)[:50],
        "only_wiki": sorted(names.get(c, str(c)) for c in theirs - ours)[:50],
        "wiki_unmapped": unmapped[:50],
    }


# ---------------------------------------------------------------- network (thin)


class Sec:
    """Polite, cached GETs against sec.gov. Every response is kept on disk, so
    a re-run (or --offline) reads files instead of asking SEC again."""

    def __init__(self, user_agent: str | None, cache_dir: Path, offline: bool = False, refresh: bool = False):
        self.cache_dir = cache_dir
        self.offline = offline
        self.refresh = refresh
        self.user_agent = user_agent
        self._client: httpx.Client | None = None
        self._last = 0.0

    def get(self, url: str, cache_name: str) -> bytes:
        path = self.cache_dir / cache_name
        if path.exists() and not self.refresh:
            return path.read_bytes()
        if self.offline:
            raise SystemExit(f"--offline: {path} is not cached")
        if self._client is None:
            self._client = httpx.Client(
                headers={"User-Agent": check_sec_user_agent(self.user_agent)}, timeout=60.0, follow_redirects=True
            )
        for attempt in range(ATTEMPTS):
            time.sleep(max(0.0, SEC_DELAY - (time.monotonic() - self._last)))
            self._last = time.monotonic()
            try:
                resp = self._client.get(url)
            except httpx.HTTPError as e:
                if attempt == ATTEMPTS - 1:
                    raise
                print(f"  {type(e).__name__} on {url}; retrying")
                time.sleep(2 * 2**attempt)
                continue
            if resp.status_code == 403:
                raise SystemExit(f"SEC returned 403 for {url}: check {SEC_UA_ENV} (it must name a person and an email)")
            if resp.status_code in (429, 500, 502, 503) and attempt < ATTEMPTS - 1:
                time.sleep(5 * 2**attempt)  # SEC throttles for ~10 minutes after bursts
                continue
            resp.raise_for_status()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(resp.content)
            return resp.content
        raise RuntimeError(f"unreachable: {url}")

    def close(self) -> None:
        if self._client:
            self._client.close()


def nport_snapshot(sec: Sec, mf: dict[str, Any], fund: str, year: int) -> tuple[Filing, NportReport, str | None]:
    """The fund's N-PORT filing nearest year end on or before it, parsed."""
    found = fund_series(mf, fund)
    if not found:
        raise SystemExit(f"{fund} is not in company_tickers_mf.json")
    _, series = found
    dateb = f"{year + 1}0331"
    params = {"action": "getcompany", "CIK": series, "type": "NPORT-P", "dateb": dateb, "owner": "include", "count": "40", "output": "atom"}
    filings = parse_filing_feed(sec.get(f"{BROWSE_URL}?{urlencode(params)}", f"feeds/{series}_{dateb}.xml"))
    # A period on or before Dec 31 is filed within ~60 days of it, so filings
    # from mid-September to mid-March hold every period worth comparing.
    window = [f for f in filings if f"{year}-09-15" <= f.filing_date <= f"{year + 1}-03-15"]
    if any(f.report_date for f in window):
        best = pick_period(((f, f.report_date or "") for f in window), year)
        window = [best[0]] if best else []
    parsed: dict[str, NportReport] = {}
    for f in window:
        parsed[f.accession] = parse_nport(sec.get(f.primary_doc_url, f"nport/{f.accession}.xml"))
    best = pick_period(((f, parsed[f.accession].period or "") for f in window), year)
    if not best:
        raise SystemExit(f"{fund}: no N-PORT-P with a report period in late {year} (filings seen: {len(filings)})")
    return best[0], parsed[best[0].accession], series


def fetch_wiki(client: httpx.Client, sp: str, year: int) -> tuple[int, str, str] | None:
    params = {
        "action": "query", "prop": "revisions", "titles": WIKI_PAGES[sp], "rvlimit": "1", "rvdir": "older",
        "rvstart": f"{year}-12-31T23:59:59Z", "rvprop": "ids|timestamp|content", "rvslots": "main",
        "format": "json", "formatversion": "2",
    }
    resp = client.get(WIKI_API, params=params)
    resp.raise_for_status()
    return wiki_revision(resp.json())


# ---------------------------------------------------------------- storage


@dataclass(frozen=True)
class Source:
    """The N-PORT filing one index's snapshot came from."""

    fund: str
    filing: Filing
    series_id: str | None
    period: str
    holdings: int
    equities: int


def store_year(
    conn: sqlite3.Connection,
    year: int,
    sources: dict[str, Source],
    members: list[Member],
    rows: list[tuple[str, Holding, int | None, str | None]],
) -> None:
    """Replace this year's constituents and sources; upsert firms. Only CIK
    firm_ids are written, so GVKEY rows cannot be touched."""
    now = datetime.now(timezone.utc).isoformat()
    mapped: dict[str, int] = defaultdict(int)
    for sp, _, cik, _ in rows:
        mapped[sp] += cik is not None
    with conn:
        conn.execute("DELETE FROM constituents WHERE fiscal_year = ?", (year,))
        conn.executemany(
            """INSERT INTO constituents (fiscal_year, sp_index, name, cusip, isin, ticker, lei, value_usd, cik, map_method, firm_id)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            [(year, sp, h.name, h.cusip, h.isin, h.ticker, h.lei, h.value_usd, cik, method, cik_firm_id(cik) if cik else None)
             for sp, h, cik, method in rows],
        )
        for sp, s in sources.items():
            conn.execute(
                """INSERT INTO constituent_sources (fiscal_year, sp_index, fund, series_id, period, accession, url,
                                                    holdings, equities, mapped, loaded_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT (fiscal_year, sp_index) DO UPDATE SET fund = excluded.fund, series_id = excluded.series_id,
                     period = excluded.period, accession = excluded.accession, url = excluded.url,
                     holdings = excluded.holdings, equities = excluded.equities, mapped = excluded.mapped,
                     loaded_at = excluded.loaded_at""",
                (year, sp, s.fund, s.series_id, s.period, s.filing.accession, s.filing.primary_doc_url,
                 s.holdings, s.equities, mapped[sp], now),
            )
        conn.executemany(
            """INSERT INTO firms (firm_id, fiscal_year, name, sp_index) VALUES (?, ?, ?, ?)
               ON CONFLICT (firm_id, fiscal_year) DO UPDATE SET name = excluded.name, sp_index = excluded.sp_index""",
            [(m.firm_id, year, m.name, m.sp_index) for m in members],
        )
        conn.executemany(
            """INSERT INTO firm_identifiers (firm_id, fiscal_year, cik, ticker, cusip, isin, lei) VALUES (?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT (firm_id, fiscal_year) DO UPDATE SET cik = excluded.cik, ticker = excluded.ticker,
                 cusip = excluded.cusip, isin = excluded.isin, lei = excluded.lei""",
            [(m.firm_id, year, m.cik, m.ticker, m.cusip, m.isin, m.lei) for m in members],
        )
    stale = conn.execute(
        f"""SELECT COUNT(*) FROM firms WHERE fiscal_year = ? AND firm_id LIKE 'cik%'
            AND firm_id NOT IN ({','.join('?' * len(members)) or "''"})""",
        [year, *(m.firm_id for m in members)],
    ).fetchone()[0]
    if stale:
        # Left in place: candidates may reference them. Delete by hand if unwanted.
        print(f"Note: {stale} CIK firms in FY{year} are no longer in the snapshot (kept)")


def store_links(conn: sqlite3.Connection, links: list[Link]) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with conn:
        conn.execute("DELETE FROM firm_links WHERE method != 'manual'")
        conn.executemany(
            """INSERT OR IGNORE INTO firm_links (legacy_id, firm_id, method, confidence, legacy_name, name, linked_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            [(lk.legacy_id, lk.firm_id, lk.method, lk.confidence, lk.legacy_name, lk.name, now) for lk in links],
        )


def relink(conn: sqlite3.Connection) -> list[Link]:
    legacy = conn.execute(
        "SELECT firm_id, name FROM firms WHERE fiscal_year = ? AND firm_id NOT LIKE 'cik%'", (LEGACY_LINK_YEAR,)
    ).fetchall()
    current = conn.execute("SELECT firm_id, MAX(name) FROM firms WHERE firm_id LIKE 'cik%' GROUP BY firm_id").fetchall()
    links = link_firms([(r[0], r[1]) for r in legacy], [(r[0], r[1]) for r in current])
    store_links(conn, links)
    by_method: dict[str, int] = defaultdict(int)
    for lk in links:
        by_method[lk.method] += 1
    linked = len({lk.legacy_id for lk in links})
    print(f"firm_links: {linked}/{len(legacy)} FY{LEGACY_LINK_YEAR} firms linked ({dict(by_method)})")
    return links


# ---------------------------------------------------------------- main


def run(conn: sqlite3.Connection, sec: Sec, year: int, wikipedia: bool = False) -> list[Member]:
    tickers = ticker_map(json.loads(sec.get(COMPANY_TICKERS_URL, "company_tickers.json")))
    mf = json.loads(sec.get(FUND_TICKERS_URL, "company_tickers_mf.json"))
    names = name_index((cik, title) for cik, title in tickers.values())

    snapshots: dict[str, tuple[str, list[Holding]]] = {}
    sources: dict[str, Source] = {}
    for sp, fund in FUNDS.items():
        filing, report, series = nport_snapshot(sec, mf, fund, year)
        equities = [h for h in report.holdings if is_common_stock(h)]
        snapshots[sp] = (report.period or "", equities)
        sources[sp] = Source(fund, filing, series, report.period or "", len(report.holdings), len(equities))
        print(f"{sp} {fund}: period {report.period} ({filing.form} {filing.accession}), {len(equities)} common stocks")

    members, rows = build_members(snapshots, tickers, names)
    # Holdings neither ticker nor name could place: ask OpenFIGI for their tickers.
    unplaced = [h.cusip or h.isin for _, h, cik, _ in rows if cik is None and (h.cusip or h.isin)]
    if unplaced:
        figi = openfigi_tickers(unplaced, CACHE_DIR / "openfigi.json", offline=sec.offline)
        members, rows = build_members(snapshots, tickers, names, figi)
    store_year(conn, year, sources, members, rows)
    counts = defaultdict(int)
    for m in members:
        counts[m.sp_index] += 1
    print(f"FY{year}: {len(members)} firms ({dict(counts)})")
    unmapped = [(sp, h) for sp, h, cik, _ in rows if cik is None]
    if unmapped:
        print(f"{len(unmapped)} holdings without a CIK (in `constituents`, cik NULL):")
        for sp, h in unmapped[:40]:
            print(f"  {sp} {h.name} cusip={h.cusip} isin={h.isin} ticker={h.ticker}")

    if wikipedia:
        with httpx.Client(headers={"User-Agent": check_sec_user_agent(sec.user_agent)}, timeout=60.0) as client:
            for sp in FUNDS:
                rev = fetch_wiki(client, sp, year)
                if not rev:
                    print(f"{sp}: no Wikipedia revision before {year}-12-31")
                    continue
                summary = {"revid": rev[0], "timestamp": rev[1], **compare_with_wiki(members, sp, wiki_tickers(rev[2]), tickers)}
                with conn:
                    conn.execute(
                        "UPDATE constituent_sources SET wiki_check = ? WHERE fiscal_year = ? AND sp_index = ?",
                        (json.dumps(summary), year, sp),
                    )
                print(f"{sp} vs Wikipedia rev {rev[0]} ({rev[1]}): both {summary['both']}, "
                      f"only N-PORT {len(summary['only_nport'])}, only Wikipedia {len(summary['only_wiki'])}")
    return members


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--year", type=int, help="fiscal year, e.g. 2024")
    parser.add_argument("--wikipedia", action="store_true", help="cross-check against Wikipedia's list as of Dec 31")
    parser.add_argument("--offline", action="store_true", help="use cached SEC files only; fail if one is missing")
    parser.add_argument("--refresh", action="store_true", help="re-download SEC files even if cached")
    parser.add_argument("--link-only", action="store_true", help="only rebuild firm_links from the manifest")
    args = parser.parse_args()
    if not args.link_only and not args.year:
        parser.error("--year is required unless --link-only")

    conn = connect(MANIFEST_PATH)
    conn.execute("PRAGMA busy_timeout = 30000")
    if not args.link_only:
        ua = env_value(SEC_UA_ENV)
        if not args.offline:
            check_sec_user_agent(ua)  # fail before any work, not halfway through
        sec = Sec(ua, CACHE_DIR / "sec", offline=args.offline, refresh=args.refresh)
        try:
            run(conn, sec, args.year, args.wikipedia)
        finally:
            sec.close()
    relink(conn)


if __name__ == "__main__":
    main()
