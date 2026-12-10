"""Discovery stage: query building and pure result scoring, then a run over a
cached fixture response (the documented Exa /search shape) on a scratch
manifest. No test touches the network."""

import json
import shutil
from pathlib import Path

import httpx
import pytest

from esg_rag import discover as D
from esg_rag.manifest import connect
from esg_rag.verify import generic_tokens, name_model

FIX = Path(__file__).parent / "fixtures"
RESPONSE = json.loads((FIX / "exa" / "search_apple.json").read_text())
APPLE = "cik0000320193"
APPLE_HOSP = "cik0001418121"
NAMES = {APPLE: "Apple Inc.", APPLE_HOSP: "Apple Hospitality REIT, Inc.", "cik0000080424": "PROCTER & GAMBLE Co"}
GENERIC = generic_tokens(NAMES.values())
MODELS = {fid: name_model(n, GENERIC) for fid, n in NAMES.items()}


def scored(url_part: str) -> D.Scored:
    index = D.stem_index(MODELS)
    hits = [(rank, r) for rank, r in enumerate(RESPONSE["results"]) if url_part in r["url"]]
    for rank, r in sorted(hits, key=lambda h: h[1]["url"] != url_part):
        return D.score_result(r, rank, MODELS[APPLE], "AAPL", D.domain_owner(r["url"], APPLE, MODELS[APPLE], index))
    raise KeyError(url_part)


# ---------------------------------------------------------------- query


def test_query_names_drop_legal_forms_and_state_tags() -> None:
    assert D.query_name("PROCTER & GAMBLE Co") == "Procter & Gamble"
    assert D.query_name("Apple Inc.") == "Apple"
    assert D.query_name("FIRST BANCORP /PR/") == "First Bancorp"
    assert D.query_name("Alphabet Inc. Class A") == "Alphabet"
    assert D.query_name("IBM") == "IBM"


def test_one_query_names_both_years_and_body_buys_no_contents() -> None:
    q = D.build_query(D.DEFAULT_QUERY, "Apple Inc.", "AAPL", (2024, 2025))
    assert q == "Apple sustainability report 2024 2025 pdf"
    assert D.build_query("{name} ({ticker}) ESG {years}", "Apple Inc.", None, (2025,)) == "Apple () ESG 2025"
    body = D.request_body(q)
    assert body["type"] == "instant" and body["numResults"] == 10
    assert "contents" not in body and "startPublishedDate" not in body  # contents cost extra; dates drop undated PDFs
    assert "sec.gov" in body["excludeDomains"]
    assert D.request_body(q, "auto", "2025-01-01")["startPublishedDate"] == "2025-01-01"


# ---------------------------------------------------------------- scoring


def test_covered_years() -> None:
    cy = D.covered_years
    assert cy("Apple ESG Data Supplement FY2024", "https://x.com/a.pdf", None, 2026) == D.YearGuess((2024,), True, "FY2024 in title")
    assert cy("Impact Report 2024-25", "https://x.com/a.pdf", None, 2026).years == (2024,)
    g = cy("2025 Sustainability Report", "https://x.com/a.pdf", "2025-04-01T00:00:00.000Z", 2026)
    assert g.years == (2024, 2025) and not g.confident  # publication year label
    g = cy("2024 Sustainability Report", "https://x.com/a.pdf", "2025-05-20T00:00:00.000Z", 2026)
    assert g.years == (2024,) and g.confident  # published after the labelled year
    assert cy("Report", "https://x.com/files/2024_Sustainability_Report.pdf", None, 2026).years == (2023, 2024)
    assert cy("Our 2030 Climate Goals Report", "https://x.com/a.pdf", None, 2026).years == ()
    assert cy("ESG report", "https://x.com/a.pdf", "2025-06-01", 2026) == D.YearGuess((2024,), False, "no year; published 2025")
    assert cy("ESG report", "https://x.com/a.pdf", None, 2026).years == ()


def test_report_type_words() -> None:
    assert D.report_type("2024 Sustainability Report", "https://x.com/a.pdf")[0] == 2
    assert D.report_type("Document", "https://x.com/GRI-Index-2024.pdf")[0] == 2
    assert D.report_type("Q4 earnings press release", "https://x.com/a.pdf")[0] < 0
    assert D.report_type("2024 Annual Report", "https://x.com/ar.pdf")[0] == -1
    assert D.report_type("Our climate commitments", "https://x.com/climate")[0] == 1
    assert D.report_type("Home", "https://x.com/")[0] == 0


def test_host_points() -> None:
    m = MODELS[APPLE]
    assert D.host_points("https://www.apple.com/x.pdf", m) == (3, "own domain")
    assert D.host_points("https://s203.q4cdn.com/x.pdf", m)[1] == "CDN"
    assert D.host_points("https://www.responsibilityreports.com/x.pdf", m)[1] == "report archive"
    assert D.host_points("https://www.ceres.org/x.pdf", m) == (-1, "unrelated host")
    assert D.host_points("https://en.wikipedia.org/wiki/Apple", m)[0] == -5


def test_domain_owned_by_another_universe_firm() -> None:
    index = D.stem_index(MODELS)
    m = MODELS[APPLE]
    assert D.domain_owner("https://www.applehospitality.com/a.pdf", APPLE, m, index) == APPLE_HOSP
    assert D.domain_owner("https://investor.apple.com/a.pdf", APPLE, m, index) is None
    assert D.domain_owner("https://www.ceres.org/a.pdf", APPLE, m, index) is None


def test_fixture_results_are_sorted_into_candidates_pages_and_skips() -> None:
    own = scored("Apple_Environmental_Progress_Report_2025")
    assert (own.decision, own.kind, own.host) == ("candidate", "pdf", 3)
    assert own.year.years == (2024, 2025)
    assert scored("Report_2024.pdf").year.years == (2023, 2024)
    supp = scored("q4cdn")
    assert supp.decision == "candidate" and supp.year == D.YearGuess((2024,), True, "FY2024 in title")
    archive = scored("responsibilityreports")
    assert archive.decision == "candidate" and archive.named  # ticker in the file name
    assert scored("https://www.apple.com/environment/").decision == "page"
    assert scored("applehospitality").decision == "skip"  # another universe firm's domain
    assert scored("press-release").decision == "skip"
    assert scored("ceres.org").decision == "skip"  # third party
    assert scored("sec-filings").decision == "skip"
    assert own.score > supp.score > scored("ceres.org").score


def test_assign_years_only_to_existing_firm_years() -> None:
    own = scored("Apple_Environmental_Progress_Report_2025")
    assert D.assign_years(own, {2024, 2025}, 2024) == [2024]  # likeliest first, one row per URL
    assert D.assign_years(own, {2025}, 2024) == [2025]
    assert D.assign_years(scored("Report_2024.pdf"), {2024, 2025}, 2024) == [2024]  # 2023 is a GVKEY year
    undated = D.score_result({"url": "https://www.apple.com/esg/report.pdf", "title": "Apple ESG Report"}, 0, MODELS[APPLE])
    assert undated.year.years == () and D.assign_years(undated, {2024, 2025}, 2025) == [2025]


def test_source_tag() -> None:
    assert D.source_tag("2026-10-01T12:00:00+00:00") == "exa_202610"


# ---------------------------------------------------------------- run on a cached response


@pytest.fixture
def manifest(tmp_path: Path) -> object:
    conn = connect(tmp_path / "manifest.sqlite")
    conn.executemany(
        "INSERT INTO firms (firm_id, fiscal_year, name, sp_index) VALUES (?, ?, ?, ?)",
        [(APPLE, 2024, NAMES[APPLE], "SP"), (APPLE, 2025, NAMES[APPLE], "SP"),
         (APPLE_HOSP, 2024, NAMES[APPLE_HOSP], "SM"), ("001690", 2023, "APPLE INC", "SP")],
    )
    conn.execute("INSERT INTO firm_identifiers (firm_id, fiscal_year, cik, ticker) VALUES (?, 2024, 320193, 'AAPL')", (APPLE,))
    conn.commit()
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / f"{APPLE}.json").write_text(json.dumps({
        "firm_id": APPLE, "name": NAMES[APPLE], "request": {}, "response": RESPONSE, "fetched_at": "2026-10-01T12:00:00+00:00",
    }))
    return conn, cache


@pytest.fixture
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a: object, **k: object) -> None:
        raise AssertionError("network used in a test")

    monkeypatch.setattr(httpx.Client, "__init__", boom)


def test_dry_run_scores_cache_and_writes_nothing(manifest: tuple, no_network: None) -> None:
    conn, cache = manifest
    stats = D.run(conn, 2024, cache_dir=cache, dry_run=True)
    assert stats["candidate"] == 4 and stats["page"] == 1 and stats["not searched"] == 1
    assert conn.execute("SELECT COUNT(*) FROM candidates").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM firm_pages").fetchone()[0] == 0


def test_run_writes_candidates_by_covered_year_and_is_idempotent(manifest: tuple, no_network: None) -> None:
    conn, cache = manifest
    for _ in range(2):
        D.run(conn, 2024, cache_dir=cache, limit=0)
    rows = conn.execute("SELECT fiscal_year, url, source, title, evidence, status FROM candidates ORDER BY url, fiscal_year").fetchall()
    got = {(r["fiscal_year"], r["url"].rsplit("/", 1)[-1]) for r in rows}
    assert got == {
        (2024, "Apple_Environmental_Progress_Report_2025.pdf"),
        (2024, "Apple_Environmental_Progress_Report_2024.pdf"),
        (2024, "Apple_ESG_Data_Supplement_FY2024.pdf"),
        (2024, "NASDAQ_AAPL_2024.pdf"),
    }
    assert {r["source"] for r in rows} == {"exa_202610"} and {r["status"] for r in rows} == {"new"}
    ev = json.loads(rows[0]["evidence"])
    assert ev["raw"]["url"] == rows[0]["url"] and "reason" in ev["year"]
    assert conn.execute("SELECT COUNT(*) FROM candidates WHERE fiscal_year = 2023").fetchone()[0] == 0
    pages = conn.execute("SELECT firm_id, url, status FROM firm_pages").fetchall()
    assert [(p["firm_id"], p["url"], p["status"]) for p in pages] == [(APPLE, "https://www.apple.com/environment/", "new")]


def test_rescoring_drops_untouched_rows_but_keeps_probed_ones(manifest: tuple, no_network: None) -> None:
    conn, cache = manifest
    D.run(conn, 2024, cache_dir=cache, limit=0)
    conn.execute("UPDATE candidates SET status = 'live' WHERE url LIKE '%NASDAQ_AAPL%'")
    conn.commit()
    cached = json.loads((cache / f"{APPLE}.json").read_text())
    cached["response"]["results"] = [r for r in cached["response"]["results"] if "q4cdn" not in r["url"] and "NASDAQ" not in r["url"]]
    (cache / f"{APPLE}.json").write_text(json.dumps(cached))
    D.run(conn, 2024, cache_dir=cache, limit=0)
    urls = {r[0].rsplit("/", 1)[-1] for r in conn.execute("SELECT url FROM candidates")}
    assert "Apple_ESG_Data_Supplement_FY2024.pdf" not in urls  # never probed: removed
    assert "NASDAQ_AAPL_2024.pdf" in urls  # already probed: kept


def test_searching_needs_a_key_and_confirmation(manifest: tuple, no_network: None) -> None:
    conn, cache = manifest
    with pytest.raises(SystemExit, match="EXA_API_KEY"):
        D.run(conn, 2024, cache_dir=cache)  # Apple Hospitality is not cached
    shutil.rmtree(cache)
    cache.mkdir()
    with pytest.raises(SystemExit, match="query template"):
        D.run(conn, 2024, cache_dir=cache, template="sustainability report", api_key="k")
    with pytest.raises(SystemExit, match="No CIK firms"):
        D.run(conn, 2019, cache_dir=cache, api_key="k")


def test_search_uses_cache_after_first_call(manifest: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    conn, cache = manifest
    calls = []

    def fake_search(client: object, body: dict) -> dict:
        calls.append(body["query"])
        return {"results": [], "costDollars": {"total": 0.004}}

    monkeypatch.setattr(D, "exa_search", fake_search)
    monkeypatch.setattr(D, "REQUEST_GAP", 0)
    D.run(conn, 2024, cache_dir=cache, api_key="test-key")
    D.run(conn, 2024, cache_dir=cache, api_key="test-key")
    assert calls == ["Apple Hospitality REIT sustainability report 2024 2025 pdf"]
    saved = json.loads((cache / f"{APPLE_HOSP}.json").read_text())
    assert saved["request"]["query"] == calls[0] and saved["response"]["results"] == []


def test_spend_cap_stops_searching(manifest: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    conn, cache = manifest
    (cache / f"{APPLE}.json").unlink()
    calls = []
    monkeypatch.setattr(D, "exa_search", lambda c, b: calls.append(b) or {"results": [], "costDollars": {"total": 0.004}})
    monkeypatch.setattr(D, "REQUEST_GAP", 0)
    stats = D.run(conn, 2024, cache_dir=cache, api_key="k", max_dollars=0.005)
    assert len(calls) == 1 and stats["not searched"] == 1
