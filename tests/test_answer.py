import dataclasses

from esg_rag.answer import (
    CONTEXT_CHARS, LIST_CONTEXT_CHARS, LIST_K, LIST_PASSAGE_CHARS, NO_ANSWER, PASSAGE_CHARS, answer,
    build_context, clean_citations,
    is_list_question, retrieve, spread_by_firm,
)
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


def firm_hit(n: int, firm: str) -> Hit:
    return dataclasses.replace(hit(n), chunk_id=f"{firm}-{n}", firm_id=firm, firm_name=firm)


def test_list_questions_are_told_apart_from_single_company_ones() -> None:
    assert is_list_question("Which companies are producing sustainable aviation fuel?")
    assert is_list_question("which utilities plan to retire coal plants?")
    assert is_list_question("Who has SBTi-validated targets?")
    assert is_list_question("Name firms with methane targets")
    assert not is_list_question("What methane targets has ConocoPhillips set?")
    assert not is_list_question("Did ConocoPhillips earn the OGMP 2.0 Gold Standard Pathway?")


def test_spread_by_firm_keeps_rank_order_one_per_firm_then_backfills() -> None:
    ranked = [firm_hit(0, "A"), firm_hit(1, "B"), firm_hit(2, "A"), firm_hit(3, "B"), firm_hit(4, "C")]
    assert [h.chunk_id for h in spread_by_firm(ranked, k=3)] == ["A-0", "B-1", "C-4"]
    # Too few companies to fill k: the next-best hits fill the gap, still in rank order.
    assert [h.chunk_id for h in spread_by_firm(ranked, k=4)] == ["A-0", "B-1", "A-2", "C-4"]
    assert spread_by_firm([], k=3) == []


def test_retrieve_widens_only_list_questions() -> None:
    asked: list[int] = []

    def search_fn(q, f, k):  # type: ignore[no-untyped-def]
        asked.append(k)
        # Two companies hog the top six; the 7th-ranked company is the one a list answer needs.
        firms = ["AIR1", "AIR2", "AIR1", "AIR2", "AIR1", "AIR2", "MAKER", "AIR1"] + [f"F{i}" for i in range(k)]
        return [firm_hit(i, f) for i, f in enumerate(firms[:k])]

    single, chars, budget = retrieve("What methane targets has ConocoPhillips set?", None, 6, search_fn)
    assert asked[-1] == 6 and len(single) == 6 and (chars, budget) == (PASSAGE_CHARS, CONTEXT_CHARS)

    listed, chars, budget = retrieve("Which companies make sustainable aviation fuel?", None, 6, search_fn, hosted_only=True)
    assert asked[-1] > LIST_K and len(listed) == LIST_K
    assert (chars, budget) == (PASSAGE_CHARS, LIST_CONTEXT_CHARS)  # full passages, bigger budget
    firms = [h.firm_id for h in listed]
    assert "MAKER" in firms and len(set(firms)) == len(firms)

    _, chars, budget = retrieve("Which companies make SAF?", None, 6, search_fn, hosted_only=False)
    assert (chars, budget) == (LIST_PASSAGE_CHARS, CONTEXT_CHARS)  # the local model's 4k context


def test_list_answers_fit_all_passages_in_either_budget() -> None:
    hits = [firm_hit(i, f"F{i}") for i in range(LIST_K)]
    hits = [dataclasses.replace(h, text="word " * 600) for h in hits]  # longer than any passage limit
    _, hosted = build_context(hits, max_chars=LIST_CONTEXT_CHARS, passage_chars=PASSAGE_CHARS)
    _, local = build_context(hits, max_chars=CONTEXT_CHARS, passage_chars=LIST_PASSAGE_CHARS)
    assert len(hosted) == LIST_K and len(local) == LIST_K
