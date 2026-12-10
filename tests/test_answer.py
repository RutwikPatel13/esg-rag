from esg_rag.answer import NO_ANSWER, answer, build_context, clean_citations
from esg_rag.models import Hit


def hit(n: int, text: str = "Scope 1 emissions fell 12% to 925,239 tCO2e.") -> Hit:
    return Hit(
        chunk_id=f"c{n}", sha256=f"s{n}", firm_id="007620", firm_name="MURPHY OIL CORP", fiscal_year=2023,
        section_path=("Climate", "Emissions"), page_start=21 + n, page_end=21 + n, kind="text", text=text,
        parent_text="", url=f"https://example.com/r{n}.pdf", score=1.0, lexical_rank=1, dense_rank=1,
    )


def test_build_context_numbers_passages_and_respects_budget() -> None:
    hits = [hit(i, "x " * 400) for i in range(5)]

    context, used = build_context(hits, max_chars=2_000, passage_chars=500)

    assert context.startswith("[1] MURPHY OIL CORP · FY2023 · Climate › Emissions · p. 21\n")
    assert "[2] MURPHY OIL CORP" in context
    assert len(used) < 5 and len(context) <= 2_000


def test_build_context_always_keeps_the_top_passage() -> None:
    _, used = build_context([hit(0, "y" * 5_000)], max_chars=100, passage_chars=200)
    assert len(used) == 1


def test_clean_citations_drops_out_of_range_numbers() -> None:
    text, cited = clean_citations("Murphy cut Scope 1 [2]. Methane fell [1, 7]. Other [9] .", n_passages=3)
    assert text == "Murphy cut Scope 1 [2]. Methane fell [1]. Other."
    assert cited == [2, 1]


def test_answer_is_grounded_with_resolved_citations() -> None:
    hits = [hit(0), hit(1)]

    result = answer(
        "Murphy Scope 1?",
        search_fn=lambda q, f, k: hits,
        llm_fn=lambda system, user: "<think></think>Murphy's FY2023 Scope 1 was 925,239 tCO2e [2].",
    )

    assert result.grounded
    assert result.text == "Murphy's FY2023 Scope 1 was 925,239 tCO2e [2]."
    assert [c.n for c in result.citations] == [2]
    assert result.citations[0].url == "https://example.com/r1.pdf#page=22"


def test_uncited_or_refused_answers_are_not_grounded() -> None:
    hits = [hit(0)]
    uncited = answer("q", search_fn=lambda q, f, k: hits, llm_fn=lambda s, u: "Murphy is doing great.")
    refused = answer("q", search_fn=lambda q, f, k: hits, llm_fn=lambda s, u: NO_ANSWER)
    bogus = answer("q", search_fn=lambda q, f, k: hits, llm_fn=lambda s, u: "Fact [5].")

    for result in (uncited, refused, bogus):
        assert not result.grounded and result.citations == [] and result.text == NO_ANSWER


def test_no_hits_skips_the_llm() -> None:
    def fail(system: str, user: str) -> str:
        raise AssertionError("LLM should not be called")

    assert not answer("q", search_fn=lambda q, f, k: [], llm_fn=fail).grounded


# ---------------------------------------------------------------- provider chain (fake providers, no network)

from collections.abc import Iterator  # noqa: E402

import httpx  # noqa: E402
import pytest  # noqa: E402

from esg_rag import answer as answer_mod  # noqa: E402
from esg_rag.answer import (  # noqa: E402
    ChainStream, LLMUnavailable, Provider, StreamError, answer_stream, chain_label, chat, configured_providers,
)

GEMINI = Provider("gemini", "https://gemini.test", "flash-lite", "k1", 30)
GROQ = Provider("groq", "https://groq.test", "qwen", "k2", 30)
LOCAL = Provider("local", "http://localhost:11434/v1", "qwen3:4b-instruct")


def status_error(code: int) -> httpx.HTTPStatusError:
    req = httpx.Request("POST", "https://x.test/chat/completions")
    return httpx.HTTPStatusError(f"HTTP {code}", request=req, response=httpx.Response(code, request=req, text="busy"))


def fake_streams(behaviour: dict[str, list[str] | Exception], calls: list[str]):
    def stream_fn(p: Provider, system: str, user: str) -> Iterator[str]:
        calls.append(p.name)
        b = behaviour[p.name]
        if isinstance(b, Exception):
            raise b
        for i, d in enumerate(b):
            if d == "!":
                raise status_error(500)  # fails after it has started answering
            yield d
    return stream_fn


def test_configured_providers_skip_missing_keys_and_fall_back_to_local() -> None:
    env = {"ESG_RAG_LLM_ORDER": "gemini,groq", "GROQ_API_KEY": "secret"}
    chain = configured_providers(env)
    assert [p.name for p in chain] == ["groq"] and chain[0].model == "qwen/qwen3.8-27b" and chain[0].timeout == 30
    assert "secret" not in repr(chain[0])  # keys never reach logs or tracebacks

    assert [(p.name, p.model) for p in configured_providers({})] == [("local", "qwen3:4b-instruct")]
    assert chain_label(configured_providers({})) == "qwen3:4b-instruct"  # /api/health unchanged without hosted keys

    both = configured_providers({"GEMINI_API_KEY": "a", "GROQ_API_KEY": "b", "ESG_RAG_LLM_ORDER": "groq, gemini,local",
                                 "ESG_RAG_GEMINI_MODEL": "other", "ESG_RAG_GEMINI_URL": "https://g.test/v1/"})
    assert [p.name for p in both] == ["groq", "gemini", "local"]
    assert both[1].url == "https://g.test/v1" and both[1].model == "other"
    assert chain_label(both) == "groq:qwen/qwen3.8-27b > gemini:other > local:qwen3:4b-instruct"
    with pytest.raises(ValueError):
        configured_providers({"ESG_RAG_LLM_ORDER": "openai"})


@pytest.mark.parametrize("error", [status_error(429), status_error(503), httpx.ReadTimeout("slow"),
                                   httpx.ConnectError("refused"), StreamError("gemini stream error")])
def test_stream_falls_back_before_the_first_token(error: Exception) -> None:
    calls: list[str] = []
    s = ChainStream([GEMINI, GROQ], "sys", "user", fake_streams({"gemini": error, "groq": ["a", "b"]}, calls))
    assert list(s) == ["a", "b"]
    assert calls == ["gemini", "groq"] and s.provider == GROQ and s.fallbacks == 1


@pytest.mark.parametrize("code", [400, 401, 404])
def test_client_errors_are_raised_not_hidden_by_a_fallback(code: int) -> None:
    calls: list[str] = []
    with pytest.raises(httpx.HTTPStatusError):
        list(ChainStream([GEMINI, GROQ], "s", "u", fake_streams({"gemini": status_error(code), "groq": ["a"]}, calls)))
    assert calls == ["gemini"]


def test_no_fallback_after_the_first_token() -> None:
    calls: list[str] = []
    out: list[str] = []
    with pytest.raises(httpx.HTTPStatusError):
        for d in ChainStream([GEMINI, GROQ], "s", "u", fake_streams({"gemini": ["a", "!"], "groq": ["x"]}, calls)):
            out.append(d)
    assert out == ["a"] and calls == ["gemini"]


def test_all_providers_failing_names_each_and_single_provider_keeps_its_error() -> None:
    with pytest.raises(LLMUnavailable, match="gemini: HTTP 429; groq: timed out"):
        list(ChainStream([GEMINI, GROQ], "s", "u",
                         fake_streams({"gemini": status_error(429), "groq": httpx.ReadTimeout("t")}, [])))
    # Local-only chain: the original ConnectError reaches the API ("is Ollama running?").
    with pytest.raises(httpx.ConnectError):
        list(ChainStream([LOCAL], "s", "u", fake_streams({"local": httpx.ConnectError("refused")}, [])))


def test_closing_the_chain_closes_the_provider_stream() -> None:
    closed: list[str] = []

    def stream_fn(p: Provider, system: str, user: str) -> Iterator[str]:
        try:
            yield from ["a", "b", "c"]
        finally:
            closed.append(p.name)

    s = ChainStream([GEMINI], "s", "u", stream_fn)
    assert next(s) == "a"
    s.close()
    assert closed == ["gemini"]


def test_chat_falls_back_too() -> None:
    def chat_fn(p: Provider, system: str, user: str) -> str:
        if p.name == "gemini":
            raise status_error(503)
        return "from groq [1]"

    assert chat("s", "u", [GEMINI, GROQ], chat_fn) == "from groq [1]"
    with pytest.raises(LLMUnavailable):
        chat("s", "u", [GEMINI, GROQ], lambda p, s, u: (_ for _ in ()).throw(status_error(429)))


def test_answer_stream_records_the_answering_provider() -> None:
    hits = [hit(0)]
    stream_fn = lambda s, u: ChainStream(  # noqa: E731
        [GEMINI, GROQ], s, u, fake_streams({"gemini": status_error(429), "groq": ["Scope 1 fell [1]."]}, []))
    done = list(answer_stream("q", search_fn=lambda q, f, k: hits, stream_fn=stream_fn))[-1]
    assert done.answer.grounded and done.answer.provider == "groq:qwen"
    assert done.answer.timings["llm_fallbacks"] == 1.0


def test_stream_once_parses_sse_and_raises_on_in_stream_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.host == "gemini.test":
            body = 'data: [{"error": {"code": 503, "message": "overloaded"}}]\n\n'
        else:
            body = ('data: {"choices": [{"delta": {"role": "assistant"}}]}\n\n'
                    'data: {"choices": [{"delta": {"content": "Hi "}}]}\n\n: keep-alive\n\n'
                    'data: {"choices": [{"delta": {"content": "[1]"}}]}\n\ndata: [DONE]\n\n')
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(answer_mod.httpx, "stream", lambda method, url, **kw: client.stream(method, url, **kw))

    assert list(answer_mod.stream_once(GROQ, "s", "u")) == ["Hi ", "[1]"]
    assert seen[0].headers["authorization"] == "Bearer k2" and seen[0].url.path == "/chat/completions"
    with pytest.raises(StreamError):
        list(answer_mod.stream_once(GEMINI, "s", "u"))
