import httpx

from esg_rag.probe import classify, total_size


def test_classify_live_pdf_even_with_leading_bytes() -> None:
    assert classify(206, b"\x00\x00%PDF-1.7") == "live"
    assert classify(200, b"%PDF-1.4") == "live"


def test_classify_html_served_with_200_is_not_pdf() -> None:
    assert classify(200, b"<!DOCTYPE html>") == "not_pdf"


def test_classify_error_statuses() -> None:
    assert classify(404, b"") == "dead"
    assert classify(410, b"") == "dead"
    assert classify(403, b"") == "blocked"
    assert classify(429, b"") == "retry"
    assert classify(503, b"") == "retry"


def test_total_size_prefers_content_range_total() -> None:
    headers = httpx.Headers({"content-range": "bytes 0-1023/5242880", "content-length": "1024"})
    assert total_size(headers) == 5_242_880


def test_total_size_falls_back_to_content_length_when_range_ignored() -> None:
    assert total_size(httpx.Headers({"content-length": "777"})) == 777


def test_total_size_unknown() -> None:
    assert total_size(httpx.Headers({"content-range": "bytes 0-1023/*"})) is None
    assert total_size(httpx.Headers({})) is None
