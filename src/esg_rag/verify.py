"""Decide which firm-year each fetched document really belongs to.

    python -m esg_rag.verify                     # every fetched FY2023 candidate
    python -m esg_rag.verify --firm 004640       # one firm (repeatable)
    python -m esg_rag.verify --dry-run           # score and print, write nothing
    python -m esg_rag.verify --eval eval/verify_labels.csv   # precision/recall vs hand labels

The 2024 pipeline matched URLs to companies by first word or initials, so many
candidates are another company's report, another year's, or not a report at
all. For each (document, firm, year) candidate this writes one `doc_firms` row:

- accepted: the firm's name is well evidenced (URL host, cover, mention
  count), the report covers the fiscal year, and it is an ESG-type report.
- rejected: the evidence says it is someone else's document, another year's
  report, or a press release / filing.
- uncertain: anything in between. Precision matters more than recall: a
  citation credited to the wrong company is worse than a missing document.

Document types: sustainability / ESG / CSR / impact / climate / TCFD reports,
their data supplements (GRI/SASB indexes, ESG data sheets) and CDP
questionnaire responses can be accepted. Investor presentations, assurance statements, policies, annual
reports and anything without ESG wording on the cover are at best uncertain.
Press releases and SEC filings are rejected.

Years: a report counts for FY N when it covers FY N's data, in Compustat's
convention (a fiscal year ending January-May belongs to the previous
calendar year, so NVIDIA's "FY2023" is FY2022). Many reports are named for
their publication year ("2023 ESG Report", data for 2022), so the text's own
statements ("year ended December 31, 2022", "fiscal 2023") win over the cover
label, and the PDF creation date breaks ties. A "2023/2024" or "2023-24"
label counts as 2023. A CDP questionnaire for year N reports year N-1.

Identity: the firm's name (normalized from Compustat's truncated, abbreviated
form) must show up on the cover and throughout the text, ideally with a
matching URL host. Documents where the name only appears as part of another
name ("Neiman Marcus"), next to another legal entity ("Calix Limited"), or
where another universe firm dominates ("Kimco" in a deck claimed by RPT
Realty) are rejected; a missing second name word ("Delta" but never "Delta
Air") makes the pair uncertain.

Reports for another year: when a claim is rejected only because the report
covers a different year (stated outright, not guessed) and `firms` has that
firm-year, verify also writes a row for the year it covers, decided by the
same rules for that year. The candidate-year row stays rejected.

The score is the plain sum of the signed points listed in `reasons`, so every
verdict can be traced to its evidence. At most one firm is accepted per
document and year; other claimants are rejected. A re-run replaces the
`doc_firms` rows of the candidates it covers, including rows it derived for
other years.
"""

import argparse
import csv
import json
import re
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import unquote, urlsplit

from esg_rag.config import DATA_DIR, MANIFEST_PATH
from esg_rag.manifest import connect
from esg_rag.parse import read_ir

FISCAL_YEAR = 2023
EARLY_PAGES = 3  # cover and first spreads, where the publisher names itself
YEAR_PAGES = 8  # "year ended December 31, 2022" sits in the intro or "about this report"

# Identity points for a match. An own report on a CDN host with an image-only
# cover still reaches 5 through early-page and body mentions; third-party
# documents that merely mention the firm stay below it.
MATCH_POINTS = 5
WEAK_POINTS = 3
# A single-word name used in lowercase more often than this is an ordinary
# word in the document ("target", "popular") and its mentions prove little.
COMMON_WORD_SHARE = 0.1

# Compustat legal-form and share-class tokens, dropped before matching.
SUFFIXES = {
    "INC", "INCORPORATED", "CORP", "CORPORATION", "CP", "CO", "COS", "COMPANY", "COMPANIES",
    "LTD", "LIMITED", "PLC", "NV", "SA", "AG", "SE", "LLC", "LP", "HOLDINGS", "HOLDING",
    "HLDGS", "HLDG", "HLDNG", "HOLDNGS", "GROUP", "GRP", "CL", "THE", "REDH", "COM",
}
# "DE" so that "DuPont de Nemours" matches DUPONT DE NEMOURS despite the lowercase.
STOPWORDS = {"AND", "OF", "THE", "DE"}
# Compustat abbreviations, applied to firm names and to document words alike,
# so "Intl" in a document and "INTL" in a name both become INTERNATIONAL.
ABBREVIATIONS = {
    "INTL": "INTERNATIONAL", "PPTYS": "PROPERTIES", "PPTY": "PROPERTY", "SVCS": "SERVICES",
    "SVC": "SERVICE", "SERVS": "SERVICES", "MGMT": "MANAGEMENT", "RESRTS": "RESORTS",
    "BLDG": "BUILDING", "SOLTNS": "SOLUTIONS", "SOLTN": "SOLUTION", "LABS": "LABORATORIES",
    "LAB": "LABORATORIES", "FINL": "FINANCIAL", "INVS": "INVESTORS", "INVST": "INVESTMENT",
    "INVT": "INVESTMENT", "MTG": "MORTGAGE", "ASSN": "ASSOCIATION", "NATL": "NATIONAL",
    "AMER": "AMERICAN", "ENTMT": "ENTERTAINMENT", "TRPTN": "TRANSPORTATION", "BNKING": "BANKING",
    "SYS": "SYSTEMS", "MFG": "MANUFACTURING", "INDS": "INDUSTRIES", "RLTY": "REALTY",
    "PRODS": "PRODUCTS", "SFTWR": "SOFTWARE", "WHSL": "WHOLESALE", "TR": "TRUST",
    "TECH": "TECHNOLOGIES", "TECHNO": "TECHNOLOGIES", "TECHNOLOGY": "TECHNOLOGIES",
    "PHARMA": "PHARMACEUTICALS", "HLTH": "HEALTH", "BANCSHRS": "BANCSHARES", "GLBL": "GLOBAL",
    "SOLUTNS": "SOLUTIONS", "CTRS": "CENTERS", "CMNTYS": "COMMUNITIES", "COMMUNICATNS": "COMMUNICATIONS",
}
# Generic for ESG reports even if few firm names use them: a match on these
# alone says nothing about which company wrote the document.
GENERIC_EXTRA = {
    "ENERGY", "FINANCIAL", "GLOBAL", "INTERNATIONAL", "AMERICAN", "AMERICA", "NATIONAL",
    "UNITED", "FIRST", "GENERAL", "SYSTEMS", "SERVICES", "SOLUTIONS", "TECHNOLOGIES",
    "RESOURCES", "INDUSTRIES", "PROPERTIES", "REALTY", "TRUST", "BANCORP", "BANK", "CAPITAL",
    "HEALTH", "HEALTHCARE", "MEDICAL", "POWER", "WATER", "ELECTRIC", "COMMUNICATIONS",
    "PARTNERS", "MANAGEMENT", "INVESTMENT", "INVESTORS", "PRODUCTS", "BRANDS", "SUSTAINABLE",
    "ENVIRONMENTAL", "CLIMATE", "DATA", "NEW", "WORLD", "USA", "US", "INVESTMENTS", "REIT",
    "SCIENCES", "LABORATORIES", "PHARMACEUTICALS", "THERAPEUTICS", "WORLDWIDE", "ENTERPRISES",
}
# What firms append to their name in a domain: apacorp.com, udrinc.com.
HOST_SUFFIXES = {
    "corp", "corporation", "company", "inc", "co", "group", "global", "us", "usa", "ir",
    "investors", "esg", "sustainability", "hq", "s",
}
# Hosts that serve many companies' files: neither evidence for nor against.
# Entries ending in "." are host prefixes (cdn.example.com); the rest are
# matched anywhere in host + path.
CDN_HOSTS = (
    "q4cdn.com", "ctfassets.net", "amazonaws.com", "cloudfront.net", "investorroom.com",
    "website-files.com", "sitecorecontenthub.cloud", "getbynder.com", "reol.com", "gcs-web.com",
    "azureedge.net", "hubspotusercontent", "/hubfs/", "akamaihd.net", "windows.net",
    "q4web.com", "cision.com", "netdna-ssl.com", "googleusercontent.com", "wp.com",
    "squarespace.com", "brandfolder.com", "contentstack.io", "sanity.io", "imgix.net",
    "workiva.com", "bynder.com", "issuu.com", "prismic.io", "ir-cloud.com", "s3.",
    "storage.googleapis.com", "cdn.", "assets.", "widen.net", "irpass", "quartr", "dam.",
    "kc-usercontent.com", "octanecdn.com", "shopify.com", "metrio.net", "cdn-website.com",
)
ESG_PAGE = re.compile(
    r"sustainab|\besg\b|environmental,? social|responsib|\bcsr\b|climate|\btcfd\b|"
    r"citizenship|stewardship|\bgri\b|\bsasb\b|net[- ]zero|emissions",
    re.I,
)
MONTHS = "january|february|march|april|may|june|july|august|september|october|november|december"
# Legal forms that a US-listed Compustat name would show if it had them,
# grouped so "Ltd" in the document matches "LIMITED" in the name.
# Inc/Corp/Co are left out: Compustat and the report itself disagree on those
# too often for them to signal a different company.
_FORM_GROUPS = [
    {"LIMITED", "LTD"}, {"PLC"}, {"AG"}, {"SA"}, {"NV"}, {"GMBH"}, {"BHD", "BERHAD"}, {"SPA"},
    {"ASA"}, {"PTY"}, {"PTE"}, {"PVT"}, {"PBC"}, {"AB"}, {"OYJ"}, {"BV"}, {"SRL"}, {"GROUP", "GRP"}, {"HOLDINGS", "HLDGS", "HOLDING", "HLDG", "HLDNG"},
]
ENTITY_FORMS = {f: g for g in _FORM_GROUPS for f in g}
LOOSE_FORMS = {"GROUP", "GRP", "HOLDINGS", "HLDGS", "HOLDING", "HLDG", "HLDNG"}
US_FORMS = {"INC", "INCORPORATED", "CORP", "CORPORATION", "CO", "COMPANY"}
# Capitalized words next to a name that do not make it a different name.
NOT_NAME_NEIGHBORS = SUFFIXES | STOPWORDS | {
    "OUR", "AT", "BY", "FOR", "TO", "IN", "ON", "WITH", "FROM", "AS", "A", "AN", "IS", "ITS",
    "REPORT", "SUSTAINABILITY", "ESG", "THIS", "WE", "ABOUT", "DEAR", "SINCE", "WHY", "HOW",
    "FOUNDATION", "EMPLOYEES", "TEAM", "WAY", "CARES", "GIVES", "GIVING",
}


# ---------------------------------------------------------------- names


def tokenize(text: str) -> list[str]:
    """Words with case kept. "AT&T" and "PG&E" stay whole; possessives are
    dropped so "Kimco's" is "Kimco"."""
    words = re.findall(r"[A-Za-z0-9]+(?:[&'’][A-Za-z0-9]+)*", text)
    return [re.sub(r"['’][sS]$", "", w) for w in words]


def canon(word: str) -> str:
    up = re.sub(r"[&'’]", "", word.upper())
    return ABBREVIATIONS.get(up, up)


def clean_firm_name(name: str) -> str:
    """Strip Compustat decorations: "HUB GROUP INC  -CL A", "FIRST BANCORP/NC", "(THE)"."""
    name = re.sub(r"\s+-\S.*$", "", name.upper().strip())
    name = re.sub(r"/[A-Z]{2,3}$", "", name.strip()).replace("(THE)", " ")
    # "FULLER (H. B.) CO" is H.B. Fuller; "HENRY (JACK) & ASSOCIATES" is Jack Henry.
    return re.sub(r"^(\S+)\s+\(([^)]+)\)", r"\2 \1", name.strip())


def core_tokens(name: str) -> list[str]:
    tokens = [canon(t) for t in tokenize(clean_firm_name(name))]
    tokens = [t for t in tokens if t not in STOPWORDS]
    while len(tokens) > 1 and tokens[-1] in {"A", "B", "C"}:  # share classes
        tokens.pop()
    return [t for t in tokens if t not in SUFFIXES] or tokens


def generic_tokens(names: Iterable[str], min_df: int = 4) -> set[str]:
    """Tokens shared by several firm names (plus a hand list) are not distinctive."""
    df = Counter(t for n in names for t in set(core_tokens(n)))
    return {t for t, c in df.items() if c >= min_df} | GENERIC_EXTRA


@dataclass(frozen=True)
class NameModel:
    name: str
    core: tuple[str, ...]  # canonical tokens without legal suffixes
    distinctive: tuple[str, ...]  # core tokens that are not generic
    phrase: tuple[str, ...]  # leading run of core tokens through the last distinctive one
    truncated: bool  # Compustat may have cut the last word short (names cap at ~28 chars)


def name_model(name: str, generic: set[str], compustat: bool = True) -> NameModel:
    """`compustat` names (GVKEY firms) may be cut at ~28 characters; SEC names
    (CIK firms) are not, so their last word is matched whole."""
    core = tuple(core_tokens(name))
    distinctive = tuple(t for t in core if t not in generic and len(t) > 1)
    if distinctive:
        last = max(i for i, t in enumerate(core) if t == distinctive[-1])
        phrase = core[: last + 1]
    else:
        phrase = core
    return NameModel(name, core, distinctive, phrase, truncated=compustat and len(name.strip()) >= 24)


# ---------------------------------------------------------------- text statistics


@dataclass
class Text:
    """Word statistics of a span of text, for name matching."""

    words: list[str]  # case kept
    canon_words: list[str]
    caps: Counter  # canonical word -> times written capitalized
    lowers: Counter  # canonical word -> times written in lowercase
    ngrams: Counter  # n-grams (n <= 4) of capitalized canonical words, stopwords removed


def text_stats(text: str) -> Text:
    words = tokenize(text)
    canon_words = [canon(w) for w in words]
    caps: Counter = Counter()
    lowers: Counter = Counter()
    for w, c in zip(words, canon_words):
        (lowers if w.islower() else caps)[c] += 1
    # Only capitalized runs: "Waste Management" names a company, "waste
    # management" is a topic every report covers.
    seq = [(c, not w.islower()) for w, c in zip(words, canon_words) if c not in STOPWORDS]
    ngrams: Counter = Counter()
    for n in range(2, 5):
        for i in range(len(seq) - n + 1):
            window = seq[i : i + n]
            if all(cap for _, cap in window):
                ngrams[tuple(c for c, _ in window)] += 1
    return Text(words, canon_words, caps, lowers, ngrams)


@dataclass
class DocText:
    """Everything verify reads from one IR, computed once per document."""

    sha256: str
    page_count: int
    title: str
    created: tuple[int, int] | None
    early_raw: str  # metadata title + first EARLY_PAGES pages
    year_raw: str  # first YEAR_PAGES pages
    full: Text
    early: Text
    esg_share: float  # share of pages with ESG wording


def page_text(page: dict[str, Any]) -> str:
    return "\n".join(line[0] for b in page["blocks"] for line in b["lines"])


def created_year_month(created: str | None) -> tuple[int, int] | None:
    """PDF dates look like "D:20240416123543-04'00'"."""
    m = re.match(r"D?:?(\d{4})(\d{2})?", created or "")
    if not m or not 1990 <= int(m.group(1)) <= 2100:
        return None
    return int(m.group(1)), int(m.group(2) or 1)


def doc_text(ir: dict[str, Any]) -> DocText:
    pages = [page_text(p) for p in ir["pages"]]
    meta = ir.get("metadata") or {}
    title = (meta.get("title") or "").strip()
    early = "\n".join([title, *pages[:EARLY_PAGES]])
    return DocText(
        sha256=ir["sha256"],
        page_count=ir["page_count"],
        title=title,
        created=created_year_month(meta.get("creationDate")),
        early_raw=early,
        year_raw="\n".join([title, *pages[:YEAR_PAGES]]),
        full=text_stats("\n".join(pages)),
        early=text_stats(early),
        esg_share=sum(bool(ESG_PAGE.search(p)) for p in pages) / len(pages) if pages else 0.0,
    )


# ---------------------------------------------------------------- identity


def phrase_count(t: Text, phrase: tuple[str, ...], truncated: bool = False) -> int:
    """Mentions of a name phrase. A single word counts only when capitalized,
    because "popular" or "target" in running text is not a company."""
    if len(phrase) == 1:
        word = phrase[0]
        hits = t.caps.get(word, 0)
        if truncated and not hits and len(word) >= 4:
            hits = sum(c for w, c in t.caps.items() if w.startswith(word))
        return hits
    key = phrase[:4]
    hits = t.ngrams.get(key, 0)
    if truncated and not hits and len(key[-1]) >= 3:
        hits = sum(c for g, c in t.ngrams.items() if len(g) == len(key) and g[:-1] == key[:-1] and g[-1].startswith(key[-1]))
    return hits


def lowercase_share(t: Text, word: str) -> float:
    lower = t.lowers.get(word, 0)
    total = lower + t.caps.get(word, 0)
    return lower / total if total else 0.0


def name_mentions(t: Text, model: NameModel) -> tuple[int, tuple[str, ...]]:
    """Mentions of the firm and the form that was counted. Reports often drop
    the rest of the legal name ("Gilead" for GILEAD SCIENCES), so a long,
    distinctive word that is never used in lowercase also counts."""
    best = (phrase_count(t, model.phrase, model.truncated), model.phrase)
    for w in model.distinctive:
        if (w,) == model.phrase or len(w) < 4 or lowercase_share(t, w) > COMMON_WORD_SHARE:
            continue
        c = t.caps.get(w, 0)
        if c > 2 * best[0]:  # the longer form wins unless the short one clearly dominates
            best = (c, (w,))
    return best


def compound_neighbor(t: Text, word: str, core: tuple[str, ...]) -> tuple[str, int] | None:
    """Detect a one-word name that mostly appears inside a longer, different
    name, as MARCUS does in "Neiman Marcus". Returns that name and its count."""
    left: Counter = Counter()
    right: Counter = Counter()
    total = 0
    for i, (w, c) in enumerate(zip(t.words, t.canon_words)):
        if c != word or w.islower():
            continue
        total += 1
        for j, side in ((i - 1, left), (i + 1, right)):
            if 0 <= j < len(t.words):
                n, nc = t.words[j], t.canon_words[j]
                if n[:1].isupper() and nc not in NOT_NAME_NEIGHBORS and nc not in core and not nc.isdigit():
                    side[nc] += 1
    if total < 3:
        return None
    if left:
        n, c = left.most_common(1)[0]
        if c / total >= 0.5:
            return f"{n.title()} {word.title()}", c
    if right:
        # A real name is often followed by a brand line ("Marcus Theatres"),
        # so the right side needs a stronger majority.
        n, c = right.most_common(1)[0]
        if c / total >= 0.7:
            return f"{word.title()} {n.title()}", c
    return None


def host_labels(url: str) -> list[str]:
    host = (urlsplit(url).hostname or "").lower()
    return [p for label in host.split(".") for p in re.split(r"[-_]", label) if p]


def path_words(url: str) -> list[str]:
    path = unquote(urlsplit(url).path)
    return [w.upper() for w in re.split(r"[^A-Za-z0-9]+", path) if w]


def is_cdn(url: str) -> bool:
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    full = host + parts.path.lower()
    return any(host.startswith(h) if h.endswith(".") else h in full for h in CDN_HOSTS)


def _name_stems(model: NameModel) -> set[str]:
    """Ways a firm spells itself in a domain: "slgreen", "murphyoil", "fifththird"."""
    stems = {"".join(model.phrase).lower(), "".join(model.distinctive).lower()}
    stems |= {"".join(model.core[:k]).lower() for k in range(1, len(model.core) + 1)}
    stems |= {d.lower() for d in model.distinctive}
    if len(model.core) >= 2 and all(len(t) >= 3 for t in model.core[:2]):
        stems.add((model.core[0][:3] + model.core[1][:3]).lower())  # albint.com for ALBANY INTL
    return {s for s in stems if len(s) >= 2}


def host_evidence(url: str, model: NameModel, common: set[str] = frozenset()) -> tuple[int, str | None]:
    """Points for the URL host, and any word the host adds after the name.

    3: a label is the name, optionally plus a suffix like "corp" or "esg"
       (apacorp.com, ugiesg.com, daveandbusters.com). 2: a label starts with
       the name and goes on (strideproperty.co.nz, blackhillsenergy.com); the
       leftover word is returned, since "Stride Property" in the text may then
       be a different company. 1: a label contains a long distinctive word
       (bnymellon.com).
    Words in `common` (ordinary words in this document, like "waste") are not
    trusted inside longer labels such as greenwaste.com.
    """
    stems = _name_stems(model)
    labels = host_labels(url)
    labels += [lb.replace("and", "") for lb in labels if "and" in lb]
    for label in labels:
        for stem in stems:
            if label == stem or (label.startswith(stem) and label[len(stem) :] in HOST_SUFFIXES):
                if len(stem) >= 3 or label == stem:
                    return 3, None
    for label in labels:
        for stem in sorted(stems, key=len, reverse=True):
            if len(stem) >= 4 and stem.upper() not in common and label.startswith(stem):
                return 2, label[len(stem) :]
    for label in labels:
        if any(len(d) >= 5 and d not in common and d.lower() in label for d in model.distinctive):
            return 1, None
    return 0, None


def host_match(url: str, model: NameModel) -> int:
    return host_evidence(url, model)[0]


def path_match(url: str, model: NameModel) -> bool:
    words = path_words(url)
    joined = "".join(model.phrase)
    for w in words:
        if w == joined or (len(joined) >= 5 and w.startswith(joined)):
            return True
        if any(w == d for d in model.distinctive if len(d) >= 4):
            return True
    n = len(model.phrase)  # "Installed-Building-Products" spread over path words
    return n > 1 and any(tuple(canon(w) for w in words[i : i + n]) == model.phrase for i in range(len(words)))


@dataclass(frozen=True)
class Rival:
    """Another universe firm that is named prominently in the document."""

    model: NameModel
    mentions: int


def find_rivals(doc: DocText, models: Iterable[NameModel], urls: list[str]) -> list[Rival]:
    """Universe firms that look like the document's publisher: named at least
    five times, and on the cover or in the URL. Firms known only by generic
    words, or by a word the document also uses in lowercase, are skipped,
    since they would match half the reports in the set."""
    out = []
    for m in models:
        if not m.distinctive:
            continue
        if len(m.phrase) == 1 and (len(m.phrase[0]) < 3 or lowercase_share(doc.full, m.phrase[0]) > COMMON_WORD_SHARE):
            continue
        c = phrase_count(doc.full, m.phrase)
        if c < 5:
            continue
        if len(m.core) > len(m.phrase) and not phrase_count(doc.full, m.core[:4], m.truncated):
            continue  # "Independent Directors" is not INDEPENDENT BANK CORP
        if phrase_count(doc.early, m.phrase) or any(host_match(u, m) == 3 or path_match(u, m) for u in urls):
            out.append(Rival(m, c))
    return out


@dataclass(frozen=True)
class Identity:
    points: int
    reasons: tuple[str, ...]
    blocker: str | None  # a reason strong enough to reject on its own
    doubt: str | None  # a reason to hold back acceptance
    mentions: int


def other_entity_form(
    t: Text, word: str, model: NameModel, host_leftover: str | None = None, min_count: int = 3, strict: bool = False
) -> tuple[str, int] | None:
    """A continuation the firm's name does not have, written after it more
    often than the firm's own: a legal form ("Calix Limited" in a document
    claimed by CALIX INC, "Timken India Limited" for THE TIMKEN CO) or the
    word the URL host adds after the name ("Stride Property" on
    strideproperty.co.nz, claimed by STRIDE INC).

    `strict` keeps only foreign legal forms (Limited, PLC, AG...) and drops
    Group/Holdings and host words, which a firm's own brands use too
    ("Chubb Group", "Black Hills Energy")."""
    own_tokens = {canon(w) for w in tokenize(model.name)}
    own_next = (set(model.core) | own_tokens | US_FORMS) - {word}
    own = 0
    forms: Counter = Counter()
    leftovers: Counter = Counter()
    n_words = len(t.canon_words)
    for i, c in enumerate(t.canon_words[:-1]):
        if c != word or t.words[i].islower():
            continue
        nxt = t.canon_words[i + 1]
        if nxt in own_next:
            own += 1
            continue
        if not strict and host_leftover and len(nxt) >= 3 and nxt not in STOPWORDS and host_leftover.startswith(nxt.lower()):
            leftovers[" ".join(t.words[i : i + 2])] += 1
        # The form may follow one more name word: "Del Monte Pacific Limited".
        for j in (i + 1, i + 2):
            form = t.canon_words[j] if j < n_words else ""
            if form in ENTITY_FORMS and not own_tokens & ENTITY_FORMS[form] and not (strict and form in LOOSE_FORMS):
                if j == i + 2 and not t.words[i + 1][:1].isupper():
                    break
                forms[" ".join(t.words[i : j + 1])] += 1
                break
    # A foreign legal form must clearly outnumber the firm's own: BNY Mellon
    # reports name "BNY Mellon SA/NV", a subsidiary, next to the parent.
    total = sum(forms.values())
    if total >= min_count and total > 3 * own:
        return forms.most_common(1)[0][0], total
    # A brand word from the host only counts when the firm never names itself:
    # Black Hills Corp reports as "Black Hills Energy" but also as itself.
    leftover_total = sum(leftovers.values())
    if leftover_total >= min_count and own == 0:
        return leftovers.most_common(1)[0][0], leftover_total
    return None


def identity_evidence(doc: DocText, url: str, model: NameModel, rivals: list[Rival]) -> Identity:
    """Pure: score how well the document is evidenced as this firm's own."""
    pts = 0
    reasons: list[str] = []
    blockers: list[str] = []
    host = urlsplit(url).hostname or ""
    common = {w for w in model.distinctive if lowercase_share(doc.full, w) > COMMON_WORD_SHARE}

    h, leftover = host_evidence(url, model, common)
    if h == 3:
        pts += h
        reasons.append(f"+{h} URL host {host} matches name")
    elif h:
        pts += h
        reasons.append(f"+{h} URL host {host} partly matches name")
    elif not is_cdn(url):
        # Mild: own reports are often re-hosted (subsidiary sites, industry
        # bodies), and wrong-company documents fail on the text anyway.
        pts -= 1
        reasons.append(f"-1 hosted on unrelated site {host}")
    if path_match(url, model):
        pts += 1
        reasons.append("+1 name in URL path")

    mentions, form = name_mentions(doc.full, model)
    label = " ".join(form).title()
    # A shorter name inside a longer universe name (CROWN in "Crown Castle")
    # is that firm's mention, not ours.
    for r in rivals:
        if r.model.name != model.name and len(r.model.phrase) > len(form) and any(
            r.model.phrase[i : i + len(form)] == form for i in range(len(r.model.phrase))
        ):
            mentions = max(0, mentions - r.mentions)

    if phrase_count(doc.early, form, model.truncated):
        pts += 2
        reasons.append(f"+2 '{label}' on cover or first pages")

    if not doc.full.words:
        reasons.append("+0 no extractable text (scanned?)")
    else:
        density = mentions / max(doc.page_count, 1)
        # Short supplements cannot mention the firm ten times; scale the bar.
        p = 3 if mentions >= max(5, min(10, doc.page_count)) and density >= 0.3 else 2 if mentions >= 5 else 1 if mentions >= 2 else -2
        pts += p
        reasons.append(f"{p:+d} '{label}' mentioned {mentions}x in {doc.page_count} pages")

    if len(form) == 1 and mentions and lowercase_share(doc.full, form[0]) > 0.5:
        pts -= 2
        reasons.append(f"-2 '{label}' is mostly an ordinary word here")

    # Matching on part of the name: the next word of the name must show up
    # somewhere, or "Delta" may be Delta Electronics, "Planet" Planet Labs.
    doubt = None
    start = next((i for i in range(len(model.core)) if model.core[i : i + len(form)] == form), 0)
    longer = model.core[start : start + len(form) + 1]
    if mentions >= 2 and len(longer) > len(form) and not phrase_count(doc.full, longer, model.truncated):
        pts -= 2
        doubt = f"'{' '.join(longer).title()}' never appears, only '{label}'"
        reasons.append(f"-2 {doubt}")

    if len(form) == 1 and mentions:
        compound = compound_neighbor(doc.full, form[0], model.core)
        if compound:
            pts -= 4
            blockers.append(f"name mostly appears as part of '{compound[0]}'")
            reasons.append(f"-4 name mostly appears as part of '{compound[0]}' ({compound[1]}x)")
    if mentions:
        # On the cover a single "Timken India Limited" is enough; in the body
        # it takes several, since reports list subsidiaries.
        foreign = other_entity_form(doc.early, form[-1], model, min_count=1, strict=True) or other_entity_form(
            doc.full, form[-1], model, leftover
        )
        if foreign:
            pts -= 4
            blockers.append(f"names a different entity, '{foreign[0]}'")
            reasons.append(f"-4 names a different entity, '{foreign[0]}' ({foreign[1]}x)")

    others = [r for r in rivals if r.model.name != model.name and r.model.phrase != model.phrase]
    if others:
        top = max(others, key=lambda r: r.mentions)
        if top.mentions >= 3 * (mentions + 1):
            pts -= 4
            blockers.append(f"document appears to belong to {top.model.name}")
            reasons.append(f"-4 document appears to belong to {top.model.name} ({top.mentions} vs {mentions} mentions)")
    return Identity(pts, tuple(reasons), blockers[0] if blockers else None, doubt, mentions)


# ---------------------------------------------------------------- report year


@dataclass(frozen=True)
class YearEvidence:
    report_year: int | None
    status: str  # ok | ambiguous | unknown
    reasons: tuple[str, ...]


YEAR = r"(20[12]\d)"
RANGE_RE = re.compile(r"\b(20[12]\d)\s*[-–—/]\s*(?:20)?([12]\d)\b")
FISCAL_RE = re.compile(r"\b(?:fiscal(?:\s+year)?|FY)\s*'?(20[12]\d|[12]\d)\b", re.I)
# (pattern, weight). "About this report" statements of the reporting period
# are explicit, so they outweigh incidental phrases like "in 2022, we".
DATA_YEAR_RES = [
    (re.compile(rf"\b(?:calendar|fiscal|reporting)\s+(?:year|period)\s+(?:of\s+)?{YEAR}\b", re.I), 2),
    (re.compile(rf"\b{YEAR}\s+(?:calendar|fiscal|reporting)\s+(?:year|period)\b", re.I), 2),
    (re.compile(rf"\b(?:ended|ending|to|through|until|[-–])\s+(?:{MONTHS})\s+\d{{1,2}},?\s+{YEAR}\b", re.I), 1),
    # Only year-end: "as of June 30, 2023" is usually a snapshot taken while writing.
    (re.compile(rf"\bas\s+of\s+december\s+31,?\s+{YEAR}\b", re.I), 1),
    (re.compile(rf"\bin\s+{YEAR},?\s+(?:we|our)\b", re.I), 1),
    (re.compile(rf"\b{YEAR}\s+(?:highlights|performance|data|at\s+a\s+glance|by\s+the\s+numbers|annual\s+(?:net\s+)?(?:sales|revenue))\b", re.I), 1),
    # Past-tense results: "tons of CO2e emitted in 2022", "recycled 70k tons ... in 2022".
    (re.compile(rf"\b[A-Za-z][a-z]{{2,}}ed\s+(?:[\w,&$%+'’-]+\s+){{0,10}}?in\s+{YEAR}\b"), 1),
]
_JAN_MAY = r"(?:january|february|march|april|may)\s+\d{1,2},?\s+20[12]\d"
# A fiscal year that ends January-May: "year ended January 28, 2023",
# "fiscal 2023 (April 1, 2022 to March 31, 2023)", "FY2023 ... through May 31, 2023".
EARLY_FYE_RE = re.compile(
    rf"\byear\s+end(?:ed|ing)\s+(?:on\s+)?{_JAN_MAY}"
    rf"|\b(?:fiscal|FY)[^.]{{0,80}}?(?:ended|ending|through|to|[-–])\s+{_JAN_MAY}"
    rf"|\b(?:{MONTHS})\s+\d{{1,2}},?\s+20[12]\d,?\s*(?:to|through|[-–])\s*{_JAN_MAY}",
    re.I,
)
# CDP questionnaires are named for the response year and report the year before.
CDP_RE = re.compile(rf"\bCDP\b[^\n]{{0,40}}?{YEAR}|climate change {YEAR}\b|{YEAR}\s+CDP\b", re.I)
RANGE_CONTEXT_RE = re.compile(r"report|review|update|\besg\b|sustainab|impact|responsib|fiscal|\bFY", re.I)
LABEL_RE = re.compile(
    rf"\b{YEAR}\s+(?:[A-Za-z,&()\-]+\s+){{0,6}}?(?:report|review|update|highlights|summary|index|disclosure)\b"
    rf"|\b(?:report|review|update)\s+{YEAR}\b",
    re.I,
)
PUBLISHED_RE = re.compile(
    rf"(?:©|\(c\)|copyright|published|issued|released)\s*(?:in\s+|on\s+)?(?:(?:{MONTHS})\s+(?:\d{{1,2}},?\s+)?)?{YEAR}",
    re.I,
)


def _full_year(y: str) -> int:
    return int(y) if len(y) == 4 else 2000 + int(y)


def cover_label_year(cover: str) -> tuple[int | None, str]:
    """The year printed with the report title: "2023 ESG Report",
    "Sustainability Report 2022/2023" (ranges return the first year). The
    returned kind is "range", "label" or "loose" (a bare year on the cover)."""
    text = PUBLISHED_RE.sub(" ", cover)
    for m in RANGE_RE.finditer(text):
        a, b = int(m.group(1)), _full_year(m.group(2))
        # A range is a report label only in the title block or next to report
        # words; "United Way's 2021-2022 Chairman's Division" in an awards list
        # is not.
        near = text[max(0, m.start() - 40) : m.end() + 40]
        if b == a + 1 and (m.start() < 300 or RANGE_CONTEXT_RE.search(near)):
            return a, "range"
    labels = Counter(int(m.group(1) or m.group(2)) for m in LABEL_RE.finditer(text))
    if labels:
        return labels.most_common(1)[0][0], "label"
    years = Counter(int(y) for y in re.findall(rf"\b{YEAR}\b", text))
    if years:
        return years.most_common(1)[0][0], "loose"
    return None, ""


def data_years(text: str) -> tuple[Counter, bool]:
    """Years the text says its data is for ("fiscal 2023", "year ended
    December 31, 2022", "2022 highlights"), in Compustat fiscal years.

    Compustat assigns a fiscal year that ends January-May to the previous
    calendar year, so Best Buy's "fiscal 2024" (ended February 3, 2024) is
    FY2023. When the text shows such a year end, every year is shifted back
    by one; the flag says so.
    """
    found: Counter = Counter()
    # One statement can match several patterns ("In 2022, we reduced..."); count
    # each year mention once, at its strongest weight. Fiscal-year statements
    # are the clearest a report makes, so they weigh 2.
    by_pos: dict[int, tuple[int, int]] = {m.start(1): (_full_year(m.group(1)), 2) for m in FISCAL_RE.finditer(text)}
    for rx, weight in DATA_YEAR_RES:
        for m in rx.finditer(text):
            pos = m.start(1)
            if weight > by_pos.get(pos, (0, 0))[1]:
                by_pos[pos] = (_full_year(m.group(1)), weight)
    for year, weight in by_pos.values():
        found[year] += weight
    if EARLY_FYE_RE.search(text):
        return Counter({y - 1: c for y, c in found.items()}), True
    return found, False


def detect_report_year(cover: str, year_text: str, url: str, created: tuple[int, int] | None) -> YearEvidence:
    """Pure: which year's data a report covers, and how sure that is."""
    reasons: list[str] = []
    label, kind = cover_label_year(cover)
    if label is None:
        filename = unquote(urlsplit(url).path.rsplit("/", 1)[-1])
        label, kind = cover_label_year(re.sub(r"[_\-+.]", " ", filename))
        if label is not None:
            kind = "file name " + kind
    if label is not None:
        reasons.append(f"cover year {label} ({kind})")
    if created:
        reasons.append(f"PDF created {created[0]}-{created[1]:02d}")

    # Data can't be for a year that had not started when the PDF was made;
    # such mentions are targets ("by 2025") or forecasts.
    raw, shifted = data_years(year_text)
    if shifted:
        reasons.append("fiscal year ends Jan-May: Compustat FY is the year before")
    found = Counter({y: c for y, c in raw.items() if not created or y <= created[0]})
    top = found.most_common(2)
    data_year = None
    if top and top[0][1] >= 2 and (len(top) == 1 or top[0][1] >= 2 * top[1][1]):
        data_year = top[0][0]
        reasons.append(f"text describes {data_year} data ({', '.join(f'{y}: {c}' for y, c in top)})")

    cdp = CDP_RE.search(cover[:400])
    if cdp and data_year is None:
        y = int(next(g for g in cdp.groups() if g))
        reasons.append(f"CDP {y} questionnaire reports {y - 1}")
        return YearEvidence(y - 1, "ok", tuple(reasons))
    if data_year is not None:
        # The text's own statement beats the cover, except that a strong label
        # far from it means the phrase matcher caught a side remark.
        if label is None or kind.endswith("loose") or data_year in (label, label - 1):
            return YearEvidence(data_year, "ok", tuple(reasons))
    if label is None:
        if created:
            reasons.append("no year on cover; guessed from PDF date")
            return YearEvidence(created[0] - 1, "ambiguous", tuple(reasons))
        return YearEvidence(None, "unknown", tuple(reasons + ["no year found"]))
    if kind.endswith("range"):
        return YearEvidence(label, "ok", tuple(reasons))
    if created is None:
        return YearEvidence(label, "ambiguous", tuple(reasons + ["no PDF date to confirm the label"]))
    cy, cm = created
    if cy == label + 1 or (cy > label + 1 and kind.endswith("label")):
        return YearEvidence(label, "ok" if kind.endswith("label") else "ambiguous", tuple(reasons))
    if cy == label:
        # A "2023 Sustainability Report" made in 2023 usually reports 2022.
        reasons.append(f"labelled {label} and created the same year: may report {label - 1}")
        return YearEvidence(label, "ambiguous", tuple(reasons))
    reasons.append("PDF date does not fit the cover year")
    return YearEvidence(label, "ambiguous", tuple(reasons))


# ---------------------------------------------------------------- document type


ESG_REPORT_RE = re.compile(
    r"(sustainab\w*|\besg\b|environmental,? social|responsibility|\bcsr\b|impact|climate|tcfd|"
    r"citizenship|stewardship|environment\w*|resiliency|purpose|\bgri\b|\bsasb\b)[\s\S]{0,60}?"
    r"(report|review|update|progress|summary|highlights|disclosure|index|data|factsheet|fact sheet)"
    r"|\btcfd\b|task ?force on climate|\bcdp\b|report on (sustainab|esg|corporate responsib|impact)",
    re.I,
)


def classify_doc_type(title: str, cover: str, url: str, page_count: int, esg_share: float) -> tuple[str, str]:
    """Pure: (kind, reason). Kinds: report, supplement, presentation,
    press_release, filing, annual_report, assurance, policy, other."""
    filename = unquote(urlsplit(url).path.rsplit("/", 1)[-1])
    # The title block: what a reader sees first. The wider window catches
    # report names printed after a cover photo caption or a table of contents.
    head = f"{title}\n{filename}\n{cover[:400]}".lower()
    wide = f"{head}\n{cover[:3000]}".lower()
    first = cover[:1500].lower()
    if re.search(r"news release|press release|globe ?newswire|business ?wire|pr ?newswire|for immediate release", first):
        return "press_release", "press release"
    if re.search(r"form 10-k|securities and exchange commission|proxy statement|notice of (the )?annual (general )?meeting", first):
        return "filing", "SEC filing or proxy"
    if page_count <= 15 and re.search(r"assurance statement|verification statement|independent (limited )?assurance|independent accountant", first):
        return "assurance", "assurance/verification statement"
    esg_report = ESG_REPORT_RE.search(head)
    # Many real reports are laid out in PowerPoint, so its default title alone
    # does not make a deck; the words on the cover or in the file name do.
    if re.search(r"presentation|investor day|esg day|webinar|earnings call|cover slide", head.replace(title.lower(), "")) or (
        re.search(r"powerpoint|presentation|cover slide", title.lower()) and not esg_report
    ):
        return "presentation", "presentation slides"
    if re.search(r"\bcdp\b[\s\S]{0,80}?(questionnaire|climate change|response)|climate change 20\d\d\s+c0\.", head):
        # Rich climate disclosure in a fixed format; accepted like a supplement.
        return "supplement", "CDP questionnaire response"
    if re.search(r"\b(gri|sasb|tcfd)\b[\s\S]{0,40}?index|data (sheet|supplement|table)|fact ?sheet|esg data|performance data", head):
        if page_count < 40:
            return "supplement", "ESG data supplement or index"
    if re.search(r"\bpolicy\b|code of (business )?conduct|position statement|human rights statement", head) and page_count < 20:
        return "policy", "policy or position statement"
    if re.search(r"\bannual report\b|integrated report|annual review", head) and not re.search(
        r"annual (report on )?(sustainab|esg|responsib|impact|environment)|(sustainab\w*|esg|responsibility) annual report", head
    ):
        return "annual_report", "annual report"
    if esg_report:
        return "report", "sustainability/ESG report"
    if ESG_REPORT_RE.search(wide) and not re.search(r"\bannual report\b|integrated report|10-k", head):
        return "report", "sustainability/ESG report (named on early pages)"
    if esg_share >= 0.6:
        return "report", f"ESG wording on {esg_share:.0%} of pages"
    return "other", "no ESG report wording on cover"


# ---------------------------------------------------------------- verdict


@dataclass
class Verdict:
    sha256: str
    firm_id: str
    fiscal_year: int
    url: str
    verdict: str
    score: float
    report_year: int | None
    reasons: list[str]
    source_firm: str | None = None  # set on rows derived from another year's candidate


def decide(identity: Identity, year: YearEvidence, kind: tuple[str, str], fiscal_year: int, page_count: int) -> tuple[str, float, list[str]]:
    """Pure: combine identity, year and type evidence into a verdict."""
    reasons = list(identity.reasons)
    score = float(identity.points)
    blockers: list[str] = []
    doubts: list[str] = []

    if identity.blocker:
        blockers.append(identity.blocker)
    elif identity.points < WEAK_POINTS:
        blockers.append("firm not identified in document")
    elif identity.points < MATCH_POINTS:
        doubts.append("weak firm evidence")
    if identity.doubt and not identity.blocker:
        doubts.append(identity.doubt)

    ry = year.report_year
    reasons.extend(year.reasons)
    if ry is None:
        doubts.append("report year unknown")
    elif ry != fiscal_year:
        if year.status == "ok":
            score -= 3
            reasons.append(f"-3 covers {ry}")
            blockers.append(f"covers {ry}, not FY{fiscal_year}")
        else:
            score -= 1
            reasons.append(f"-1 probably covers {ry}")
            doubts.append(f"probably covers {ry}, not FY{fiscal_year}")
    elif year.status == "ok":
        score += 2
        reasons.append(f"+2 covers FY{fiscal_year}")
    else:
        doubts.append(f"FY{fiscal_year} not certain")

    k, why = kind
    if k in ("report", "supplement"):
        score += 1
        reasons.append(f"+1 type: {why}")
        if page_count < 4 and k == "report":
            doubts.append(f"only {page_count} pages")
    elif k in ("press_release", "filing"):
        score -= 3
        reasons.append(f"-3 type: {why}")
        blockers.append(f"not a report ({why})")
    else:
        doubts.append(f"type: {why}")

    if blockers:
        return "rejected", score, reasons + [f"REJECT: {b}" for b in blockers]
    if doubts:
        return "uncertain", score, reasons + [f"UNCERTAIN: {d}" for d in doubts]
    return "accepted", score, reasons + ["ACCEPT"]


def resolve_shared(verdicts: list[Verdict], names: dict[str, str]) -> None:
    """At most one firm per document and year: keep the best accepted
    claimant and reject the others in place."""
    by_sha: dict[tuple[str, int], list[Verdict]] = defaultdict(list)
    for v in verdicts:
        by_sha[(v.sha256, v.fiscal_year)].append(v)
    for group in by_sha.values():
        accepted = sorted((v for v in group if v.verdict == "accepted"), key=lambda v: -v.score)
        if not accepted:
            continue
        owner = accepted[0]
        for v in group:
            if v is owner:
                continue
            v.verdict = "rejected"
            v.reasons.append(f"REJECT: document belongs to {names.get(owner.firm_id, owner.firm_id)}")


# ---------------------------------------------------------------- I/O


def load_candidates(conn: sqlite3.Connection, fiscal_year: int, firms: list[str] | None) -> list[sqlite3.Row]:
    sql = """
        SELECT c.firm_id, c.fiscal_year, c.url, c.sha256, f.name, d.ir_path
        FROM candidates c
        JOIN firms f USING (firm_id, fiscal_year)
        JOIN documents d ON d.sha256 = c.sha256
        WHERE c.fetch_status = 'fetched' AND c.fiscal_year = ?
    """
    params: list[Any] = [fiscal_year]
    if firms:
        # Every claimant of the firms' documents, so the one-firm-per-document
        # rule sees the competition even when only some firms are rewritten.
        sql += f""" AND c.sha256 IN (SELECT sha256 FROM candidates WHERE fiscal_year = ?
                    AND firm_id IN ({','.join('?' * len(firms))}))"""
        params += [fiscal_year, *firms]
    return conn.execute(sql + " ORDER BY c.sha256, c.firm_id", params).fetchall()


def best_url_per_firm(rows: list[sqlite3.Row], models: dict[str, NameModel]) -> list[tuple[str, str]]:
    """One (firm_id, url) claim per firm. A firm can list the same PDF under
    two URLs; the one on its own domain makes the better citation."""
    by_firm: dict[str, list[sqlite3.Row]] = defaultdict(list)
    for r in rows:
        by_firm[r["firm_id"]].append(r)
    return [
        (fid, max(rs, key=lambda r: (host_match(r["url"], models[fid]), -len(r["url"])))["url"])
        for fid, rs in by_firm.items()
    ]


def derived_verdict(
    identity: Identity, year: YearEvidence, kind: tuple[str, str], fiscal_year: int, page_count: int, verdict: str
) -> tuple[str, float, list[str]] | None:
    """Pure: a verdict for the year the report really covers, when the year was
    the only thing wrong with the claim. Returned only when that verdict is an
    acceptance: firm and type evidence must be as strong as for any accepted
    row, and the year must be stated outright (status "ok")."""
    ry = year.report_year
    if verdict != "rejected" or ry is None or ry == fiscal_year or year.status != "ok":
        return None
    d_verdict, score, reasons = decide(identity, year, kind, ry, page_count)
    if d_verdict != "accepted":
        return None
    return d_verdict, score, reasons


def derived_marker(fiscal_year: int, firm_id: str, report_year: int) -> str:
    """First reason of a derived row. write_verdicts finds the rows a run
    derived by this prefix, so it must stay stable."""
    return f"derived from FY{fiscal_year} candidate {firm_id}: covers {report_year}"


def derived_target(firm_id: str, year: int, firm_years: set[tuple[str, int]], links: dict[str, set[str]]) -> str | None:
    """Pure: the firm to file a derived row under. The candidate's own firm if
    it has a row for that year; otherwise its one linked id that does (a CIK
    firm's 2023 report goes to the GVKEY firm of FY2023)."""
    if (firm_id, year) in firm_years:
        return firm_id
    targets = {t for t in links.get(firm_id, ()) if (t, year) in firm_years}
    return targets.pop() if len(targets) == 1 else None


def verify_document(
    ir: dict[str, Any],
    claims: list[tuple[str, str]],
    models: dict[str, NameModel],
    fiscal_year: int,
    firm_years: set[tuple[str, int]] = frozenset(),
    links: dict[str, set[str]] | None = None,
) -> list[Verdict]:
    """Score every (firm_id, url) claim on one document. A claim rejected only
    for its year also yields a row for the year it covers, under the same firm
    or its linked id (see derived_target)."""
    doc = doc_text(ir)
    urls = [u for _, u in claims]
    rivals = find_rivals(doc, models.values(), urls)
    kind = classify_doc_type(doc.title, doc.early_raw, urls[0], doc.page_count, doc.esg_share)
    out = []
    for firm_id, url in claims:
        ident = identity_evidence(doc, url, models[firm_id], rivals)
        year = detect_report_year(doc.early_raw, doc.year_raw, url, doc.created)
        verdict, score, reasons = decide(ident, year, kind, fiscal_year, doc.page_count)
        out.append(Verdict(doc.sha256, firm_id, fiscal_year, url, verdict, score, year.report_year, reasons))
        derived = derived_verdict(ident, year, kind, fiscal_year, doc.page_count, verdict)
        ry = year.report_year
        target = derived_target(firm_id, ry, firm_years, links or {}) if derived and ry is not None else None
        if derived and target and ry is not None:
            d_verdict, d_score, d_reasons = derived
            d_reasons = [derived_marker(fiscal_year, firm_id, ry), *d_reasons]
            out.append(Verdict(doc.sha256, target, ry, url, d_verdict, d_score, ry, d_reasons, source_firm=firm_id))
    return out


def is_cik(firm_id: str) -> bool:
    return firm_id.lower().startswith("cik")


def normalize_firm_id(raw: str) -> str:
    """GVKEYs are zero-padded to 6 digits; "cik0000320193" ids pass as is."""
    raw = raw.strip()
    return raw.zfill(6) if raw.isdigit() and len(raw) <= 6 else raw


LINK_MIN_CONFIDENCE = 0.9  # name-matched GVKEY<->CIK links below this are too loose to file under


def load_links(conn: sqlite3.Connection) -> dict[str, set[str]]:
    """GVKEY<->CIK links from firm_links, both directions, confident ones only."""
    try:
        rows = conn.execute(
            "SELECT legacy_id, firm_id FROM firm_links WHERE confidence >= ?", (LINK_MIN_CONFIDENCE,)
        ).fetchall()
    except sqlite3.OperationalError:  # a manifest opened read-only before the table existed
        return {}
    links: dict[str, set[str]] = defaultdict(set)
    for legacy, cik in rows:
        links[legacy].add(cik)
        links[cik].add(legacy)
    return dict(links)


def run(conn: sqlite3.Connection, fiscal_year: int, firms: list[str] | None, data_dir: Path = DATA_DIR) -> list[Verdict]:
    universe = {r["firm_id"]: r["name"] for r in conn.execute("SELECT firm_id, name FROM firms WHERE fiscal_year = ?", (fiscal_year,))}
    firm_years = {(r[0], r[1]) for r in conn.execute("SELECT firm_id, fiscal_year FROM firms")}
    links = load_links(conn)
    generic = generic_tokens(universe.values())
    models = {fid: name_model(n, generic, compustat=not is_cik(fid)) for fid, n in universe.items()}
    by_sha: dict[str, list[sqlite3.Row]] = defaultdict(list)
    for r in load_candidates(conn, fiscal_year, firms):
        by_sha[r["sha256"]].append(r)

    verdicts: list[Verdict] = []
    for i, rs in enumerate(by_sha.values(), 1):
        ir = read_ir(data_dir / rs[0]["ir_path"])
        verdicts.extend(verify_document(ir, best_url_per_firm(rs, models), models, fiscal_year, firm_years, links))
        if i % 100 == 0:
            print(f"  {i}/{len(by_sha)} documents", flush=True)
    resolve_shared(verdicts, universe)
    return verdicts


def write_verdicts(conn: sqlite3.Connection, verdicts: list[Verdict], fiscal_year: int, firms: list[str] | None) -> None:
    """Replace this run's rows: the direct verdicts for the candidates' year,
    and the rows it derived for other years (found by their first reason,
    see derived_marker). Other years' direct verdicts are never touched, and
    a direct verdict replaces a derived row for the same firm-year."""
    now = datetime.now(timezone.utc).isoformat()
    if firms:
        verdicts = [v for v in verdicts if (v.source_firm or v.firm_id) in firms]
    derived_prefix = f'["derived from FY{fiscal_year} candidate '  # start of derived_marker as stored JSON
    with conn:  # one short transaction
        if firms:
            marks = ",".join("?" * len(firms))
            conn.execute(
                f"DELETE FROM doc_firms WHERE fiscal_year = ? AND firm_id IN ({marks}) AND reasons NOT LIKE '[\"derived from %'",
                [fiscal_year, *firms],
            )
            for f in firms:
                conn.execute("DELETE FROM doc_firms WHERE reasons LIKE ?", (f"{derived_prefix}{f}:%",))
        else:
            conn.execute(
                "DELETE FROM doc_firms WHERE fiscal_year = ? AND reasons NOT LIKE '[\"derived from %'", (fiscal_year,)
            )
            conn.execute("DELETE FROM doc_firms WHERE reasons LIKE ?", (f"{derived_prefix}%",))
            # Rows from before derived_marker named the source firm.
            conn.execute("DELETE FROM doc_firms WHERE reasons LIKE ?", (f'["derived from a FY{fiscal_year} candidate%',))
        direct, derived = [], []
        for v in verdicts:
            row = (v.sha256, v.firm_id, v.fiscal_year, v.url, v.verdict, v.score, v.report_year, json.dumps(v.reasons), now)
            if v.source_firm is None:
                direct.append(row)
                continue
            existing = conn.execute(
                "SELECT firm_id, verdict FROM doc_firms WHERE sha256 = ? AND fiscal_year = ?", (v.sha256, v.fiscal_year)
            ).fetchall()
            if any(r["firm_id"] == v.firm_id for r in existing):
                continue  # that year's own verdict (or an earlier derivation) wins
            owner = next((r["firm_id"] for r in existing if r["verdict"] == "accepted"), None)
            if owner and v.verdict == "accepted":
                v.verdict = "rejected"
                v.reasons.append(f"REJECT: document belongs to {owner} in FY{v.fiscal_year}")
            derived.append((*row[:4], v.verdict, *row[5:7], json.dumps(v.reasons), now))
        insert = """
            INTO doc_firms (sha256, firm_id, fiscal_year, url, verdict, score, report_year, reasons, verified_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        conn.executemany("INSERT OR REPLACE" + insert, direct)  # replaces a derived row for the same firm-year
        conn.executemany("INSERT" + insert, derived)


# ---------------------------------------------------------------- evaluation


def precision_recall(predicted: dict[tuple[str, str], str], expected: dict[tuple[str, str], str]) -> dict[str, float]:
    """Pure: precision and recall of 'accepted' on the labelled pairs."""
    keys = [k for k in expected if k in predicted]
    tp = sum(predicted[k] == "accepted" and expected[k] == "accepted" for k in keys)
    fp = sum(predicted[k] == "accepted" and expected[k] != "accepted" for k in keys)
    fn = sum(predicted[k] != "accepted" and expected[k] == "accepted" for k in keys)
    return {
        "labelled": len(keys),
        "precision": tp / (tp + fp) if tp + fp else 1.0,
        "recall": tp / (tp + fn) if tp + fn else 1.0,
        "agreement": sum(predicted[k] == expected[k] for k in keys) / len(keys) if keys else 0.0,
    }


def read_labels(path: Path) -> dict[tuple[str, str], str]:
    with path.open(newline="") as f:
        return {(r["sha256"], normalize_firm_id(r["firm_id"])): r["expected"] for r in csv.DictReader(f)}


def report(verdicts: list[Verdict], labels: dict[tuple[str, str], str] | None, fiscal_year: int = FISCAL_YEAR) -> None:
    for year in sorted({v.fiscal_year for v in verdicts}, reverse=True):
        in_year = [v for v in verdicts if v.fiscal_year == year]
        counts = Counter(v.verdict for v in in_year)
        docs = len({v.sha256 for v in in_year})
        print(
            f"FY{year}: {len(in_year)} pairs over {docs} documents: "
            + ", ".join(f"{k} {counts[k]}" for k in ("accepted", "uncertain", "rejected"))
        )
    if labels is None:
        return
    verdicts = [v for v in verdicts if v.fiscal_year == fiscal_year]  # labels are for the candidates' own year
    predicted = {(v.sha256, v.firm_id): v.verdict for v in verdicts}
    stats = precision_recall(predicted, labels)
    print(
        f"labels: {stats['labelled']:.0f}  precision(accepted) {stats['precision']:.2f}  "
        f"recall(accepted) {stats['recall']:.2f}  exact agreement {stats['agreement']:.2f}"
    )
    by_key = {(v.sha256, v.firm_id): v for v in verdicts}
    for k, want in labels.items():
        v = by_key.get(k)
        if v and v.verdict != want:
            print(f"  {k[0][:10]} {k[1]} want {want}, got {v.verdict} ({v.score:+.0f}): {'; '.join(v.reasons)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fiscal-year", type=int, default=FISCAL_YEAR)
    parser.add_argument("--firm", action="append", help="firm_id: GVKEY (padded to 6 digits) or cik...; repeatable")
    parser.add_argument("--dry-run", action="store_true", help="score and print, write nothing")
    parser.add_argument("--eval", type=Path, help="CSV of hand labels (sha256, firm_id, expected, note); implies --dry-run")
    args = parser.parse_args()

    conn = connect(MANIFEST_PATH)
    conn.execute("PRAGMA busy_timeout = 30000")  # wait out another stage's write instead of failing
    firms = [normalize_firm_id(f) for f in args.firm] if args.firm else None
    verdicts = run(conn, args.fiscal_year, firms)
    if not (args.dry_run or args.eval):
        write_verdicts(conn, verdicts, args.fiscal_year, firms)
    report(verdicts, read_labels(args.eval) if args.eval else None, args.fiscal_year)


if __name__ == "__main__":
    main()
