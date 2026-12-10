import json
from pathlib import Path
from typing import Any

from esg_rag import verify as V
from esg_rag.manifest import connect
from esg_rag.parse import write_ir

GENERIC = V.generic_tokens([]) | {"REALTY", "BANCORP"}


def make_ir(sha: str, pages: list[str], title: str = "", created: str | None = "D:20240415000000") -> dict[str, Any]:
    return {
        "sha256": sha,
        "page_count": len(pages),
        "metadata": {"title": title, "creationDate": created},
        "pages": [
            {"page": i + 1, "blocks": [{"bbox": [0, 0, 1, 1], "lines": [[line, 10.0, False] for line in p.split("\n")]}]}
            for i, p in enumerate(pages)
        ],
    }


def doc(pages: list[str], title: str = "", created: str | None = "D:20240415000000") -> V.DocText:
    return V.doc_text(make_ir("x" * 64, pages, title, created))


def model(name: str) -> V.NameModel:
    return V.name_model(name, GENERIC)


# ---------------------------------------------------------------- names


def test_firm_names_are_normalized_from_compustat_form() -> None:
    assert V.core_tokens("SCIENCE APPLICATIONS INTL CP") == ["SCIENCE", "APPLICATIONS", "INTERNATIONAL"]
    assert V.core_tokens("GAMING & LEISURE PPTYS") == ["GAMING", "LEISURE", "PROPERTIES"]
    assert V.core_tokens("HUB GROUP INC  -CL A") == ["HUB"]
    assert V.core_tokens("FIRST BANCORP/NC") == ["FIRST", "BANCORP"]
    assert V.core_tokens("FULLER (H. B.) CO") == ["H", "B", "FULLER"]
    assert V.core_tokens("AT&T INC") == ["ATT"]
    assert V.core_tokens("AMAZON.COM INC") == ["AMAZON"]


def test_generic_words_do_not_count_as_distinctive() -> None:
    m = model("FIFTH THIRD BANCORP")
    assert m.distinctive == ("FIFTH", "THIRD")
    assert m.phrase == ("FIFTH", "THIRD")
    assert model("AMERICAN FINANCIAL GROUP").distinctive == ()
    assert V.generic_tokens(["A ENERGY", "B ENERGY", "C ENERGY", "D ENERGY X"], min_df=4) >= {"ENERGY"}


def test_truncated_last_word_matches_by_prefix() -> None:
    m = model("ZOOMINFO TECHNO INC GROUPXX")  # 24+ chars, so treated as possibly truncated
    assert m.truncated
    t = V.text_stats("ZoomInfo Technologies is a go-to-market platform. ZoomInfo grew.")
    assert V.phrase_count(t, ("ZOOMINFO",)) == 2


def test_single_word_names_count_only_when_capitalized() -> None:
    t = V.text_stats("Popular Bank serves Puerto Rico. A popular product. Popular grew.")
    assert V.phrase_count(t, ("POPULAR",)) == 2
    assert V.lowercase_share(t, "POPULAR") == 1 / 3
    # Topic phrases in lowercase are not company names.
    t2 = V.text_stats("Our waste management program diverted waste.")
    assert V.phrase_count(t2, ("WASTE", "MANAGEMENT")) == 0


# ---------------------------------------------------------------- identity


def test_host_evidence_grades_how_the_domain_names_the_firm() -> None:
    assert V.host_evidence("https://www.zimmerbiomet.com/r.pdf", model("ZIMMER BIOMET HOLDINGS INC")) == (3, None)
    assert V.host_evidence("https://apacorp.com/r.pdf", model("APA CORP")) == (3, None)
    assert V.host_evidence("https://slgreen.com/r.pdf", model("SL GREEN REALTY CORP")) == (3, None)
    assert V.host_evidence("https://www.daveandbusters.com/r.pdf", model("DAVE & BUSTER'S ENTMT INC")) == (3, None)
    assert V.host_evidence("https://strideproperty.co.nz/r.pdf", model("STRIDE INC")) == (2, "property")
    assert V.host_evidence("https://www.bnymellon.com/r.pdf", model("BANK OF NEW YORK MELLON CORP")) == (1, None)
    # An ordinary word inside a longer label is not evidence.
    assert V.host_evidence("https://www.greenwaste.com/r.pdf", model("WASTE MANAGEMENT INC"), {"WASTE"})[0] == 0
    assert V.is_cdn("https://s23.q4cdn.com/files/report.pdf")
    assert not V.is_cdn("https://www.rbc.com/report.pdf")


def test_compound_name_is_detected() -> None:
    t = V.text_stats("Neiman Marcus Group. At Neiman Marcus we care. Neiman Marcus stores. Bergdorf and Neiman Marcus.")
    assert V.compound_neighbor(t, "MARCUS", ("MARCUS",)) == ("Neiman Marcus", 4)
    own = V.text_stats("The Marcus Corporation. Marcus Theatres. Marcus Hotels. Marcus grew.")
    assert V.compound_neighbor(own, "MARCUS", ("MARCUS",)) is None


def test_other_legal_entity_and_host_brand_are_detected() -> None:
    calix = V.text_stats("Calix Limited makes cement. Calix Limited is listed. Calix Limited, Australia.")
    assert V.other_entity_form(calix, "CALIX", model("CALIX INC")) == ("Calix Limited", 3)
    stride = V.text_stats("Stride Property Group. Stride Property owns malls. Stride Property Limited.")
    assert V.other_entity_form(stride, "STRIDE", model("STRIDE INC"), "property") is not None
    # A firm that also names itself is not flagged for its own brand line.
    black_hills = V.text_stats("Black Hills Energy serves. Black Hills Energy grew. Black Hills Energy. Black Hills Corporation.")
    assert V.other_entity_form(black_hills, "HILLS", model("BLACK HILLS CORP"), "energy") is None
    # On the cover one foreign legal form is enough, but Group/Holdings are not.
    cover = V.text_stats("TIMKEN INDIA LIMITED Business Responsibility Report")
    assert V.other_entity_form(cover, "TIMKEN", model("TIMKEN CO"), min_count=1, strict=True) is not None
    chubb = V.text_stats("Chubb Group of Insurance Companies")
    assert V.other_entity_form(chubb, "CHUBB", model("CHUBB LTD"), min_count=1, strict=True) is None


def test_own_report_scores_as_a_match() -> None:
    pages = ["Zimmer Biomet 2023 Sustainability Report"] + ["Zimmer Biomet reduced emissions."] * 9
    ident = V.identity_evidence(doc(pages), "https://investor.zimmerbiomet.com/r.pdf", model("ZIMMER BIOMET HOLDINGS INC"), [])
    assert ident.points >= V.MATCH_POINTS and ident.blocker is None


def test_rival_publisher_blocks_the_claimant() -> None:
    pages = ["Environmental, Social, and Governance at Kimco Realty"] + ["Kimco Realty owns centers. Kimco grew."] * 5
    d = doc(pages)
    kimco = model("KIMCO REALTY CORP")
    rivals = V.find_rivals(d, [kimco, model("ACADIA REALTY TRUST")], ["https://s1.q4cdn.com/Kimco-ESG.pdf"])
    assert [r.model.name for r in rivals] == ["KIMCO REALTY CORP"]
    ident = V.identity_evidence(d, "https://s1.q4cdn.com/Kimco-ESG.pdf", model("ACADIA REALTY TRUST"), rivals)
    assert ident.blocker == "document appears to belong to KIMCO REALTY CORP"


def test_partial_name_match_is_held_back() -> None:
    pages = ["Delta 2023 ESG report"] + ["Delta Electronics makes power supplies. Delta grew."] * 5
    ident = V.identity_evidence(doc(pages), "https://www.deltaww.com/r.pdf", model("DELTA AIR LINES INC"), [])
    assert ident.doubt is not None and "Delta Air" in ident.doubt


# ---------------------------------------------------------------- year


def test_label_published_the_next_year_covers_the_label_year() -> None:
    y = V.detect_report_year("2023 Sustainability Report", "", "https://x.com/r.pdf", (2024, 5))
    assert (y.report_year, y.status) == (2023, "ok")


def test_publication_year_naming_is_caught_by_the_text() -> None:
    cover = "2023 ESG Report"
    text = "Our annual ESG Report focuses on the 2022 reporting period (January 1 to December 31, 2022)."
    y = V.detect_report_year(cover, text, "https://x.com/r.pdf", (2023, 10))
    assert (y.report_year, y.status) == (2022, "ok")


def test_label_made_in_its_own_year_is_ambiguous() -> None:
    y = V.detect_report_year("2023 ESG Report", "", "https://x.com/r.pdf", (2023, 4))
    assert (y.report_year, y.status) == (2023, "ambiguous")


def test_year_ranges_and_cdp_questionnaires() -> None:
    assert V.detect_report_year("2023-24 ESG Report", "", "https://x.com/r.pdf", (2024, 12)).report_year == 2023
    assert V.detect_report_year("Sustainability Report 2022/2023", "", "https://x.com/r.pdf", (2023, 9)).report_year == 2022
    cdp = V.detect_report_year("Duke Energy Corporation - Climate Change 2023\nC0. Introduction", "", "https://x.com/cdp.pdf", (2023, 10))
    assert (cdp.report_year, cdp.status) == (2022, "ok")


def test_fiscal_year_ending_january_to_may_belongs_to_the_prior_year() -> None:
    text = "All data is from our fiscal year ended January 28, 2023 (Fiscal 2023). Fiscal 2023 highlights."
    y = V.detect_report_year("FISCAL 2023 SUSTAINABILITY REPORT", text, "https://x.com/r.pdf", (2023, 6))
    assert (y.report_year, y.status) == (2022, "ok")
    assert V.data_years("FY2023 (June 1, 2022, through May 31, 2023)")[1]
    assert not V.data_years("calendar year 2023 (January 1, 2023 to December 31, 2023)")[1]


def test_future_targets_are_not_data_years() -> None:
    y = V.detect_report_year("2023 Report", "In 2030, we aim... fiscal 2030 target. fiscal 2030.", "https://x.com/r.pdf", (2024, 4))
    assert y.report_year == 2023


# ---------------------------------------------------------------- type


def test_document_types() -> None:
    def kind(cover: str, title: str = "", url: str = "https://x.com/r.pdf", pages: int = 60) -> str:
        return V.classify_doc_type(title, cover, url, pages, 0.2)[0]

    assert kind("NEWS RELEASE Devon Energy Publishes 2023 Sustainability Report", pages=3) == "press_release"
    assert kind("UNITED STATES SECURITIES AND EXCHANGE COMMISSION Form 10-K") == "filing"
    assert kind("ESG Day 2023", url="https://x.com/esg-day-presentation.pdf") == "presentation"
    # PowerPoint's default title alone does not make a report a deck.
    assert kind("2023 Sustainability Report", title="PowerPoint Presentation") == "report"
    assert kind("PG&E Corporation CDP Climate Change Questionnaire 2023") == "supplement"
    assert kind("2023 GRI Index and ESG data", pages=12) == "supplement"
    assert kind("2023 Annual Report to Shareholders") == "annual_report"
    assert kind("2023 Annual Report on Sustainability") == "report"
    assert kind("Independent Limited Assurance Statement to Compass Minerals", pages=2) == "assurance"


# ---------------------------------------------------------------- verdict


def identity(points: int, blocker: str | None = None, doubt: str | None = None) -> V.Identity:
    return V.Identity(points, (f"+{points} test",), blocker, doubt, 10)


def test_decide_requires_firm_year_and_type() -> None:
    ok_year = V.YearEvidence(2023, "ok", ())
    report = ("report", "sustainability/ESG report")
    assert V.decide(identity(8), ok_year, report, 2023, 50)[0] == "accepted"
    assert V.decide(identity(4), ok_year, report, 2023, 50)[0] == "uncertain"
    assert V.decide(identity(2), ok_year, report, 2023, 50)[0] == "rejected"
    assert V.decide(identity(8, blocker="x"), ok_year, report, 2023, 50)[0] == "rejected"
    assert V.decide(identity(8, doubt="x"), ok_year, report, 2023, 50)[0] == "uncertain"
    assert V.decide(identity(8), V.YearEvidence(2022, "ok", ()), report, 2023, 50)[0] == "rejected"
    assert V.decide(identity(8), V.YearEvidence(2023, "ambiguous", ()), report, 2023, 50)[0] == "uncertain"
    assert V.decide(identity(8), ok_year, ("presentation", "deck"), 2023, 50)[0] == "uncertain"
    assert V.decide(identity(8), ok_year, ("press_release", "press release"), 2023, 3)[0] == "rejected"
    verdict, score, reasons = V.decide(identity(8), ok_year, report, 2023, 50)
    assert score == 8 + 2 + 1 and reasons[-1] == "ACCEPT"


def test_only_one_firm_is_accepted_per_document() -> None:
    def v(firm: str, verdict: str, score: float) -> V.Verdict:
        return V.Verdict("s", firm, 2023, "u", verdict, score, 2023, [])

    group = [v("A", "accepted", 9), v("B", "accepted", 12), v("C", "uncertain", 4)]
    V.resolve_shared(group, {"B": "FIFTH THIRD BANCORP"})
    assert [g.verdict for g in group] == ["rejected", "accepted", "rejected"]
    assert group[0].reasons[-1] == "REJECT: document belongs to FIFTH THIRD BANCORP"


def test_precision_recall() -> None:
    pred = {("a", "1"): "accepted", ("b", "1"): "accepted", ("c", "1"): "rejected", ("d", "1"): "uncertain"}
    want = {("a", "1"): "accepted", ("b", "1"): "rejected", ("c", "1"): "accepted", ("d", "1"): "uncertain"}
    stats = V.precision_recall(pred, want)
    assert stats["precision"] == 0.5 and stats["recall"] == 0.5 and stats["agreement"] == 0.5


# ---------------------------------------------------------------- end to end


def test_run_writes_one_row_per_claim_and_is_idempotent(tmp_path: Path) -> None:
    conn = connect(tmp_path / "m.sqlite")
    conn.executemany(
        "INSERT INTO firms (firm_id, fiscal_year, name, sp_index) VALUES (?, 2023, ?, 'SP')",
        [("004640", "FIFTH THIRD BANCORP"), ("005072", "ALLY FINANCIAL INC")],
    )
    sha = "ab" * 32
    pages = ["2023 Sustainability Report Fifth Third Bancorp"] + ["Fifth Third Bancorp lends. Fifth Third grew in 2023."] * 9
    write_ir(make_ir(sha, pages, title="2023 Sustainability Report"), tmp_path / "parsed" / f"{sha}.json.gz")
    conn.execute(
        "INSERT INTO documents (sha256, bytes, ir_path) VALUES (?, 1, ?)", (sha, f"parsed/{sha}.json.gz")
    )
    url = "https://s23.q4cdn.com/files/2023-sustainability-report.pdf"
    for firm in ("004640", "005072"):
        conn.execute(
            "INSERT INTO candidates (firm_id, fiscal_year, url, source, status, sha256, fetch_status)"
            " VALUES (?, 2023, ?, 'test', 'live', ?, 'fetched')",
            (firm, url, sha),
        )
    conn.commit()

    for _ in range(2):  # a re-run replaces its own rows
        verdicts = V.run(conn, 2023, None, data_dir=tmp_path)
        V.write_verdicts(conn, verdicts, 2023, None)

    rows = {r["firm_id"]: r for r in conn.execute("SELECT * FROM doc_firms")}
    assert len(rows) == 2
    assert rows["004640"]["verdict"] == "accepted" and rows["004640"]["report_year"] == 2023
    assert rows["005072"]["verdict"] == "rejected"
    assert "REJECT: document belongs to FIFTH THIRD BANCORP" in json.loads(rows["005072"]["reasons"])
    assert rows["004640"]["url"] == url


# ---------------------------------------------------------------- other years


def test_year_ranges_need_report_context() -> None:
    # Murphy Oil: an awards list range is not the report's label.
    cover = "2023 SUSTAINABILITY REPORT " + "x " * 200 + "United Way of Greater Houston's 2021-2022 Chairman's Division"
    assert V.cover_label_year(cover) == (2023, "label")
    assert V.cover_label_year("Sustainability Report FY 2022-23") == (2022, "range")


def test_past_tense_results_name_the_data_year() -> None:
    # Ryerson: a "2023" report whose highlights are all 2022 results.
    text = "tons of CO2e emitted in 2022, a decrease of 2%. Recycled 70k+ tons of metal back into the circular economy in 2022."
    y = V.detect_report_year("Ryerson Sustainability Report 2023", text, "https://x.com/r.pdf", (2024, 7))
    assert (y.report_year, y.status) == (2022, "ok")


def test_derived_verdict_only_when_year_is_the_sole_problem() -> None:
    report = ("report", "sustainability/ESG report")
    covers_2022 = V.YearEvidence(2022, "ok", ())
    verdict, _, _ = V.decide(identity(9), covers_2022, report, 2023, 50)
    assert verdict == "rejected"
    derived = V.derived_verdict(identity(9), covers_2022, report, 2023, 50, verdict)
    assert derived is not None and derived[0] == "accepted" and "+2 covers FY2022" in derived[2]
    # Wrong company, weak evidence, wrong type or a guessed year: nothing derived.
    assert V.derived_verdict(identity(9, blocker="x"), covers_2022, report, 2023, 50, "rejected") is None
    assert V.derived_verdict(identity(4), covers_2022, report, 2023, 50, "rejected") is None
    assert V.derived_verdict(identity(9), covers_2022, ("press_release", "pr"), 2023, 3, "rejected") is None
    assert V.derived_verdict(identity(9), V.YearEvidence(2022, "ambiguous", ()), report, 2023, 50, "uncertain") is None


def test_one_accepted_firm_per_document_and_year() -> None:
    def v(firm: str, year: int, score: float) -> V.Verdict:
        return V.Verdict("s", firm, year, "u", "accepted", score, year, [])

    group = [v("A", 2023, 9), v("B", 2022, 8), v("C", 2022, 5)]
    V.resolve_shared(group, {})
    assert [g.verdict for g in group] == ["accepted", "accepted", "rejected"]


def _seed_two_year_manifest(tmp_path: Path) -> Any:
    conn = connect(tmp_path / "m.sqlite")
    for year in (2022, 2023):
        conn.executemany(
            "INSERT INTO firms (firm_id, fiscal_year, name, sp_index) VALUES (?, ?, ?, 'SP')",
            [("007620", year, "MURPHY OIL CORP"), ("005072", year, "ALLY FINANCIAL INC")],
        )
    sha = "cd" * 32
    pages = ["2023 Sustainability Report Murphy Oil Corporation", "Data is for calendar year 2022. In 2022, we cut emissions."]
    pages += ["Murphy Oil Corporation drilled wells. Murphy grew."] * 8
    write_ir(make_ir(sha, pages, created="D:20230802000000"), tmp_path / "parsed" / f"{sha}.json.gz")
    conn.execute("INSERT INTO documents (sha256, bytes, ir_path) VALUES (?, 1, ?)", (sha, f"parsed/{sha}.json.gz"))
    url = "https://www.murphyoilcorp.com/2023-Sustainability-Report.pdf"
    for firm in ("007620", "005072"):
        conn.execute(
            "INSERT INTO candidates (firm_id, fiscal_year, url, source, status, sha256, fetch_status)"
            " VALUES (?, 2023, ?, 'test', 'live', ?, 'fetched')",
            (firm, url, sha),
        )
    conn.commit()
    return conn


def test_report_for_another_year_is_filed_under_that_year(tmp_path: Path) -> None:
    conn = _seed_two_year_manifest(tmp_path)
    for _ in range(2):  # idempotent, including the derived FY2022 rows
        V.write_verdicts(conn, V.run(conn, 2023, None, data_dir=tmp_path), 2023, None)

    rows = {(r["firm_id"], r["fiscal_year"]): r["verdict"] for r in conn.execute("SELECT * FROM doc_firms")}
    assert rows == {("007620", 2023): "rejected", ("005072", 2023): "rejected", ("007620", 2022): "accepted"}

    # Scoped to one firm: its rows (both years) are replaced, the other firm's kept.
    conn.execute("UPDATE doc_firms SET verified_at = 'stale'")
    V.write_verdicts(conn, V.run(conn, 2023, ["007620"], data_dir=tmp_path), 2023, ["007620"])
    after = {(r["firm_id"], r["fiscal_year"]): r["verified_at"] for r in conn.execute("SELECT * FROM doc_firms")}
    assert set(after) == set(rows)
    assert after[("005072", 2023)] == "stale"
    assert after[("007620", 2022)] != "stale" and after[("007620", 2023)] != "stale"


def test_rerunning_one_year_keeps_other_years_direct_verdicts(tmp_path: Path) -> None:
    # The same report URL is a candidate in two years. Re-running FY2022 must
    # not delete (or rewrite) FY2023's own accepted verdict.
    conn = connect(tmp_path / "m.sqlite")
    for year in (2022, 2023):
        conn.execute("INSERT INTO firms (firm_id, fiscal_year, name, sp_index) VALUES ('004640', ?, 'FIFTH THIRD BANCORP', 'SP')", (year,))
    sha = "ef" * 32
    pages = ["2023 Sustainability Report Fifth Third Bancorp", "This report covers calendar year 2023. In 2023, we lent more."]
    pages += ["Fifth Third Bancorp lends. Fifth Third grew."] * 8
    write_ir(make_ir(sha, pages, created="D:20240601000000"), tmp_path / "parsed" / f"{sha}.json.gz")
    conn.execute("INSERT INTO documents (sha256, bytes, ir_path) VALUES (?, 1, ?)", (sha, f"parsed/{sha}.json.gz"))
    url = "https://s23.q4cdn.com/files/2023-sustainability-report.pdf"
    for year in (2022, 2023):
        conn.execute(
            "INSERT INTO candidates (firm_id, fiscal_year, url, source, status, sha256, fetch_status)"
            " VALUES ('004640', ?, ?, 'test', 'live', ?, 'fetched')",
            (year, url, sha),
        )
    conn.commit()

    V.write_verdicts(conn, V.run(conn, 2023, None, data_dir=tmp_path), 2023, None)
    V.write_verdicts(conn, V.run(conn, 2022, None, data_dir=tmp_path), 2022, None)
    before = dict(conn.execute("SELECT * FROM doc_firms WHERE fiscal_year = 2023").fetchone())
    assert before["verdict"] == "accepted"
    V.write_verdicts(conn, V.run(conn, 2022, None, data_dir=tmp_path), 2022, None)
    V.write_verdicts(conn, V.run(conn, 2022, ["004640"], data_dir=tmp_path), 2022, ["004640"])
    after = dict(conn.execute("SELECT * FROM doc_firms WHERE fiscal_year = 2023").fetchone())
    assert after == before
    assert conn.execute("SELECT verdict FROM doc_firms WHERE fiscal_year = 2022").fetchone()[0] == "rejected"


def test_cik_firm_report_for_2023_is_filed_under_its_linked_gvkey(tmp_path: Path) -> None:
    conn = connect(tmp_path / "m.sqlite")
    conn.execute("INSERT INTO firms (firm_id, fiscal_year, name, sp_index) VALUES ('007620', 2023, 'MURPHY OIL CORP', 'MD')")
    conn.execute("INSERT INTO firms (firm_id, fiscal_year, name, sp_index) VALUES ('cik0000717423', 2024, 'MURPHY OIL CORP', 'MD')")
    conn.executemany(
        "INSERT INTO firm_links (legacy_id, firm_id, method, confidence) VALUES (?, ?, ?, ?)",
        [("007620", "cik0000717423", "name_exact", 1.0), ("999999", "cik0000717423", "name_fuzzy", 0.6)],
    )
    sha = "aa" * 32
    pages = ["2024 Sustainability Report Murphy Oil Corporation", "Data is for calendar year 2023. In 2023, we cut emissions."]
    pages += ["Murphy Oil Corporation drilled wells. Murphy grew."] * 8
    write_ir(make_ir(sha, pages, created="D:20240802000000"), tmp_path / "parsed" / f"{sha}.json.gz")
    conn.execute("INSERT INTO documents (sha256, bytes, ir_path) VALUES (?, 1, ?)", (sha, f"parsed/{sha}.json.gz"))
    conn.execute(
        "INSERT INTO candidates (firm_id, fiscal_year, url, source, status, sha256, fetch_status)"
        " VALUES ('cik0000717423', 2024, 'https://www.murphyoilcorp.com/2024-report.pdf', 'exa_202610', 'live', ?, 'fetched')",
        (sha,),
    )
    conn.commit()
    for _ in range(2):
        V.write_verdicts(conn, V.run(conn, 2024, None, data_dir=tmp_path), 2024, None)
    rows = {(r["firm_id"], r["fiscal_year"]): r["verdict"] for r in conn.execute("SELECT * FROM doc_firms")}
    assert rows == {("cik0000717423", 2024): "rejected", ("007620", 2023): "accepted"}
    # A low-confidence link is never used.
    assert V.derived_target("cik1", 2023, {("999999", 2023)}, V.load_links(conn) | {"cik1": set()}) is None


def test_firm_ids_and_truncation_by_id_kind() -> None:
    assert V.normalize_firm_id("4640") == "004640"
    assert V.normalize_firm_id("cik0000717423") == "cik0000717423"
    assert V.normalize_firm_id("0000717423") == "0000717423"
    long_name = "SCIENCE APPLICATIONS INTERNATIONAL"
    assert V.name_model(long_name, GENERIC).truncated
    assert not V.name_model(long_name, GENERIC, compustat=False).truncated
