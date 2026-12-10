"""Constituents stage: pure parsers against fixture files that mirror SEC's
formats (EDGAR Atom feed, N-PORT primary_doc.xml, company_tickers*.json) and
a MediaWiki revision, then an offline end-to-end run on a scratch manifest."""

import json
from pathlib import Path

import httpx
import pytest

from esg_rag import constituents as C
from esg_rag.manifest import connect

FIX = Path(__file__).parent / "fixtures"
SEC = FIX / "sec"


def tickers() -> dict[str, tuple[int, str]]:
    return C.ticker_map(json.loads((SEC / "company_tickers.json").read_text()))


def holding(name: str, ticker: str | None = None, value: float = 1.0) -> C.Holding:
    return C.Holding(name, None, None, None, ticker, None, "EC", "CORP", value)


# ---------------------------------------------------------------- environment


def test_env_file_parsing() -> None:
    text = '# comment\nexport A="x y"\nB=plain # trailing\nC=\'q\'\n\nnot a pair\n'
    assert C.parse_env_file(text) == {"A": "x y", "B": "plain", "C": "q"}


def test_environment_wins_over_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = tmp_path / ".env"
    env.write_text("ESG_RAG_TEST_X=from-file\n")
    monkeypatch.delenv("ESG_RAG_TEST_X", raising=False)
    assert C.env_value("ESG_RAG_TEST_X", env) == "from-file"
    monkeypatch.setenv("ESG_RAG_TEST_X", "from-env")
    assert C.env_value("ESG_RAG_TEST_X", env) == "from-env"
    assert C.env_value("ESG_RAG_TEST_MISSING", tmp_path / "nope") is None


def test_sec_user_agent_must_name_a_contact() -> None:
    for bad in (None, "", "python-httpx", "jane@usc.edu"):
        with pytest.raises(SystemExit, match="ESG_RAG_SEC_USER_AGENT"):
            C.check_sec_user_agent(bad)
    assert C.check_sec_user_agent(" Jane Doe jane@usc.edu ") == "Jane Doe jane@usc.edu"


# ---------------------------------------------------------------- SEC formats


def test_tickers_normalize_to_sec_form() -> None:
    assert C.normalize_ticker("WCC US") == "WCC"
    assert C.normalize_ticker("BRK/B") == "BRK-B"
    assert C.normalize_ticker("brk.b") == "BRK-B"
    assert C.normalize_ticker("N/A") is None
    assert C.normalize_ticker("000000000") is None
    t = tickers()
    assert t["GOOG"][0] == t["GOOGL"][0] == 1652044
    assert t["BRK-B"] == (1067983, "BERKSHIRE HATHAWAY INC")


def test_fund_series_lookup() -> None:
    mf = json.loads((SEC / "company_tickers_mf.json").read_text())
    assert C.fund_series(mf, "ivv") == (1100663, "S000004310")
    assert C.fund_series(mf, "XXXX") is None


def test_filing_feed_parses_entries_and_primary_doc_url() -> None:
    filings = C.parse_filing_feed((SEC / "feeds" / "S000004310_20250331.xml").read_bytes())
    assert [f.filing_date for f in filings] == ["2025-05-28", "2025-02-26", "2024-11-26", "2024-08-27"]
    f = filings[1]
    assert f.accession == "0001752724-25-043111" and f.form == "NPORT-P" and f.report_date is None
    assert f.primary_doc_url == "https://www.sec.gov/Archives/edgar/data/1100663/000175272425043111/primary_doc.xml"
    with_dates = C.parse_filing_feed((SEC / "feeds" / "S000004330_20250331.xml").read_bytes())
    assert [f.report_date for f in with_dates] == ["2024-12-31", "2024-09-30"]


def test_nport_holdings_and_period() -> None:
    r = C.parse_nport((SEC / "nport" / "0001752724-25-043111.xml").read_bytes())
    assert (r.series_id, r.period) == ("S000004310", "2024-12-31")
    assert len(r.holdings) == 9
    apple = r.holdings[0]
    assert (apple.name, apple.cusip, apple.isin, apple.ticker, apple.lei) == (
        "Apple Inc", "037833100", "US0378331005", None, "HWUPKR0MPOU8FGXBT394"
    )
    assert apple.value_usd == 45e9
    assert r.holdings[1].ticker == "GOOGL" and r.holdings[1].lei is None  # "N/A"
    assert r.holdings[3].ticker == "BRK-B"
    kept = [h.name for h in r.holdings if C.is_common_stock(h)]
    assert len(kept) == 7  # cash sweep fund and futures dropped
    assert not any("BlackRock" in n or "EMINI" in n for n in kept)


def test_pick_period_nearest_on_or_before_year_end() -> None:
    f = lambda acc, filed: C.Filing(acc, filed, "NPORT-P", "https://x/y/z-index.htm")  # noqa: E731
    reports = [(f("a", "2024-11-26"), "2024-09-30"), (f("b", "2025-02-26"), "2024-12-31"), (f("c", "2025-05-28"), "2025-03-31")]
    assert C.pick_period(reports, 2024)[0].accession == "b"
    assert C.pick_period(reports[:1], 2024)[1] == "2024-09-30"
    assert C.pick_period(reports[2:], 2024) is None
    amended = reports + [(C.Filing("d", "2025-03-10", "NPORT-P/A", "https://x/y/z-index.htm"), "2024-12-31")]
    assert C.pick_period(amended, 2024)[0].accession == "d"


# ---------------------------------------------------------------- names and mapping


def test_holding_names_lose_share_class_and_security_type() -> None:
    assert C.clean_holding_name("ALPHABET INC-CL A") == "ALPHABET INC"
    assert C.clean_holding_name("News Corp Class B") == "News Corp"
    assert C.clean_holding_name("Foo Industries Inc COM") == "Foo Industries Inc"
    assert C.name_key("Procter & Gamble Co/The") == C.name_key("PROCTER & GAMBLE Co") == ("PROCTER", "GAMBLE")
    assert C.name_key("Apple Inc") == C.name_key("Apple Inc.")


def test_map_by_ticker_then_unambiguous_name() -> None:
    t = tickers()
    names = C.name_index((cik, title) for cik, title in t.values())
    assert C.map_holding(holding("Whatever", "GOOGL"), t, names) == (1652044, "ticker")
    assert C.map_holding(holding("Apple Inc"), t, names) == (320193, "name")
    assert C.map_holding(holding("First Bancorp"), t, names) == (None, None)  # /PR/ and /NC/ both exist


def test_members_collapse_share_classes_and_resolve_index_moves() -> None:
    t = tickers()
    names = C.name_index((cik, title) for cik, title in t.values())
    snapshots = {
        "SP": ("2024-12-31", [holding("Alphabet Inc", "GOOGL", 15), holding("Alphabet Inc", "GOOG", 12), holding("IBM", "IBM")]),
        "MD": ("2024-11-30", [holding("IBM", "IBM"), holding("Wingstop Inc", "WING")]),
        "SM": ("2024-12-31", [holding("First Bancorp")]),
    }
    members, rows = C.build_members(snapshots, t, names)
    by_id = {m.firm_id: m for m in members}
    assert set(by_id) == {"cik0001652044", "cik0000051143", "cik0001636222"}
    assert by_id["cik0001652044"].ticker == "GOOGL"  # the larger class
    assert by_id["cik0000051143"].sp_index == "SP"  # the later snapshot wins
    assert by_id["cik0001636222"].name == "Wingstop Inc."  # SEC title
    assert [h.name for sp, h, cik, _ in rows if cik is None] == ["First Bancorp"]


def test_cik_firm_ids_cannot_collide_with_gvkeys() -> None:
    assert C.cik_firm_id(320193) == "cik0000320193"
    assert len(C.cik_firm_id(1)) == 13


def test_link_legacy_names() -> None:
    legacy = [
        ("006066", "INTL BUSINESS MACHINES CORP"),
        ("001690", "APPLE INC"),
        ("012345", "PROCTER & GAMBLE CO"),
        ("099999", "ACME WIDGETS AND GADGETS INTERNA"),  # Compustat cut it at 32 chars
        ("088888", "UNRELATED THING INC"),
        ("077777", "BERKSHIRE HATHAWAY INC"),
    ]
    current = [
        ("cik0000051143", "INTERNATIONAL BUSINESS MACHINES CORP"),
        ("cik0000320193", "Apple Inc."),
        ("cik0000080424", "PROCTER & GAMBLE Co"),
        ("cik0000000042", "Acme Widgets & Gadgets International Inc"),
        ("cik0001067983", "BERKSHIRE HATHAWAY INC"),
        ("cik0009999999", "Berkshire Hathaway Inc."),  # a duplicate: ambiguous
    ]
    links = {(lk.legacy_id, lk.firm_id): lk for lk in C.link_firms(legacy, current)}
    assert links[("006066", "cik0000051143")].method == "name_exact"
    assert links[("001690", "cik0000320193")].confidence == 0.95
    assert ("012345", "cik0000080424") in links
    assert links[("099999", "cik0000000042")].method == "name_prefix"
    assert not any(k[0] == "088888" for k in links)
    assert links[("077777", "cik0001067983")].confidence == pytest.approx(0.475)


def test_fuzzy_link_needs_a_shared_long_token() -> None:
    links = C.link_firms([("1", "GLOBAL PAYMENTS SOLUTIONS INC")], [("cik1", "Global Payments Solutions Group Corp")])
    assert links and links[0].method in ("name_exact", "name_fuzzy")
    assert not C.link_firms([("1", "US BANCORP")], [("cik1", "US FOODS")])


# ---------------------------------------------------------------- Wikipedia cross-check


def test_wiki_revision_and_tickers_from_first_table_only() -> None:
    rev = C.wiki_revision(json.loads((FIX / "wiki" / "sp500_revision.json").read_text()))
    assert rev and rev[0] == 1265958787 and rev[1].startswith("2024-12-30")
    assert C.wiki_tickers(rev[2]) == {"AAPL", "GOOGL", "GOOG", "BRK-B", "PG", "ZZZQ"}
    assert C.wiki_revision({"query": {"pages": [{"title": "x"}]}}) is None


def test_compare_with_wiki_by_cik() -> None:
    t = tickers()
    members = [
        C.Member("cik0000320193", 320193, "Apple Inc.", "SP", "2024-12-31", None, None, None, None, 1.0),
        C.Member("cik0000051143", 51143, "IBM", "SP", "2024-12-31", "IBM", None, None, None, 1.0),
    ]
    out = C.compare_with_wiki(members, "SP", {"AAPL", "GOOG", "GOOGL", "ZZZQ"}, t)
    assert out["both"] == 1
    assert out["only_nport"] == ["IBM"]
    assert out["only_wiki"] == ["GOOGL"]
    assert out["wiki_unmapped"] == ["ZZZQ"]


# ---------------------------------------------------------------- end to end, offline


@pytest.fixture
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a: object, **k: object) -> None:
        raise AssertionError("network used in a test")

    monkeypatch.setattr(httpx.Client, "__init__", boom)


def test_offline_run_writes_universe_and_links(tmp_path: Path, no_network: None) -> None:
    conn = connect(tmp_path / "manifest.sqlite")
    conn.executemany(
        "INSERT INTO firms (firm_id, fiscal_year, name, sp_index) VALUES (?, 2023, ?, 'SP')",
        [("006066", "INTL BUSINESS MACHINES CORP"), ("001690", "APPLE INC")],
    )
    conn.commit()
    sec = C.Sec(None, SEC, offline=True)
    for _ in range(2):  # idempotent
        members = C.run(conn, sec, 2024)
        C.relink(conn)

    assert len(members) == 7
    rows = {r["firm_id"]: r for r in conn.execute("SELECT * FROM firm_details WHERE fiscal_year = 2024")}
    assert set(rows) == {m.firm_id for m in members}
    assert rows["cik0000320193"]["sp_index"] == "SP" and rows["cik0000320193"]["isin"] == "US0378331005"
    assert rows["cik0000320193"]["ticker"] == "AAPL"  # N-PORT had none; SEC's main ticker
    assert rows["cik0000051143"]["sp_index"] == "SP"  # also in IJH's November snapshot
    assert rows["cik0001636222"]["sp_index"] == "MD"
    assert rows["cik0000001750"]["sp_index"] == "SM"
    sources = {r["sp_index"]: (r["fund"], r["period"], r["equities"]) for r in conn.execute("SELECT * FROM constituent_sources")}
    assert sources == {"SP": ("IVV", "2024-12-31", 7), "MD": ("IJH", "2024-11-30", 2), "SM": ("IJR", "2024-12-31", 1)}
    unmapped = conn.execute("SELECT name FROM constituents WHERE cik IS NULL").fetchall()
    assert [r[0] for r in unmapped] == ["First Bancorp"]
    assert conn.execute("SELECT COUNT(*) FROM constituents").fetchone()[0] == 10
    # Legacy rows untouched; linked by name.
    assert conn.execute("SELECT COUNT(*) FROM firms WHERE fiscal_year = 2023").fetchone()[0] == 2
    links = {(r["legacy_id"], r["firm_id"]) for r in conn.execute("SELECT * FROM firm_links")}
    assert links == {("006066", "cik0000051143"), ("001690", "cik0000320193")}


def test_manual_links_survive_relinking(tmp_path: Path) -> None:
    conn = connect(tmp_path / "manifest.sqlite")
    conn.execute("INSERT INTO firm_links (legacy_id, firm_id, method, confidence) VALUES ('000001', 'cik0000000001', 'manual', 1)")
    conn.commit()
    C.relink(conn)
    assert conn.execute("SELECT method FROM firm_links").fetchall()[0][0] == "manual"


def test_missing_cache_offline_and_missing_user_agent_fail_clearly(tmp_path: Path, no_network: None) -> None:
    with pytest.raises(SystemExit, match="not cached"):
        C.Sec(None, tmp_path, offline=True).get("https://www.sec.gov/files/company_tickers.json", "x.json")
    with pytest.raises(SystemExit, match="ESG_RAG_SEC_USER_AGENT"):
        C.Sec(None, tmp_path).get("https://www.sec.gov/files/company_tickers.json", "x.json")


def test_name_key_handles_apostrophes_sec_suffixes_and_word_order() -> None:
    from esg_rag.constituents import map_holding, name_index, name_key

    assert name_key("McDonald's Corp.") == name_key("MCDONALDS CORP")
    assert name_key("Lowe’s Cos., Inc.") == name_key("LOWES COMPANIES INC")
    assert name_key("KeyCorp") == name_key("KEYCORP /NEW/")
    assert name_key("Vertex Pharmaceuticals, Inc.") == name_key("VERTEX PHARMACEUTICALS INC / MA")

    names = name_index([(316709, "SCHWAB CHARLES CORP"), (63908, "MCDONALDS CORP")])
    schwab = C.Holding("Charles Schwab Corp. (The)", None, "808513105", None, None, None, "EC", "CORP", 1.0)
    assert map_holding(schwab, {}, names) == (316709, "name_any_order")


def test_openfigi_fallback_maps_renamed_firms_by_cusip() -> None:
    from esg_rag.constituents import figi_request, figi_ticker, map_holding

    assert figi_request(["369604301", "NL0009538784"]) == [
        {"idType": "ID_CUSIP", "idValue": "369604301", "exchCode": "US"},
        {"idType": "ID_ISIN", "idValue": "NL0009538784", "exchCode": "US"},
    ]
    result = {"data": [{"ticker": "GE", "securityType": "Common Stock"}]}
    assert figi_ticker(result) == "GE" and figi_ticker({"warning": "No identifier found."}) is None

    ge = C.Holding("GE Aerospace", None, "369604301", None, None, None, "EC", "CORP", 1.0)
    tickers = {"GE": (40545, "GENERAL ELECTRIC CO")}
    assert map_holding(ge, tickers, {}) == (None, None)
    assert map_holding(ge, tickers, {}, {"369604301": "GE"}) == (40545, "figi")
