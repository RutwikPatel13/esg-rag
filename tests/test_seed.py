from esg_rag.seed import legacy_urls


def test_skips_repeated_header_rows_and_non_urls() -> None:
    rows = [
        {"Year": "2023", "Firm_name": " 3M CO ", "file_name": " https://example.com/3m.pdf "},
        {"Year": "Year", "Firm_name": "Firm_name", "file_name": "file_name"},
        {"Year": "2023", "Firm_name": "ZOETIS INC", "file_name": ""},
        {"Year": "2023", "Firm_name": "ZOETIS INC", "file_name": "not a url"},
    ]
    assert list(legacy_urls(rows, "file_name", "Firm_name")) == [("3M CO", "https://example.com/3m.pdf")]


def test_missing_columns_are_skipped() -> None:
    rows = [{"Year": "2023"}]
    assert list(legacy_urls(rows, "file_name", "Firm_name")) == []
