"""Answer a question from retrieved report passages, with checked page citations.

    python -m esg_rag.answer "Which utilities plan to retire coal plants by 2030?"
    python -m esg_rag.answer "What is Murphy Oil's methane intensity?" --firm 007620 -k 4

Retrieval is esg_rag.search. Generation goes to any OpenAI-compatible chat
endpoint; the default is a local Ollama model, so answers cost nothing. The
model sees only numbered passages and must cite them as [n]. Citations that
point outside the list are removed, and an answer left with no valid citation
is not shown as an answer: the caller gets grounded=False and the passages.

answer_stream() is the same pipeline for the web API: it yields the numbered
passages as soon as retrieval finishes, then raw token deltas, then the
validated Answer, so a UI can show progress while keeping validation final.

Providers are tried in order (ESG_RAG_LLM_ORDER, default "gemini,groq").
A hosted provider without its API key is skipped; if none is left, the chain
is the local Ollama model alone, exactly as before hosted providers existed.
"local" may also be listed explicitly, e.g. "groq,local". The next provider
is tried on HTTP 429, 5xx, a timeout or a connection error; when streaming,
only before the first token arrives, because the UI is already showing the
first provider's text after that. Other errors (400, 401, ...) are
configuration problems and are raised, not hidden by a fallback.

Env:
  ESG_RAG_LLM_ORDER       provider names, comma-separated: gemini, groq, local
  GEMINI_API_KEY, GROQ_API_KEY
  ESG_RAG_GEMINI_URL / _MODEL, ESG_RAG_GROQ_URL / _MODEL   override the defaults below
  ESG_RAG_LLM_TIMEOUT     hosted providers' read timeout in seconds (default 30)
  ESG_RAG_LLM_URL (default http://localhost:11434/v1), ESG_RAG_LLM_MODEL
  (default qwen3:4b-instruct), ESG_RAG_LLM_KEY: the "local" provider.
"""

import argparse
import json
import logging
import os
import re
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field

import httpx

from esg_rag.models import Hit, SearchFilters

LLM_URL = os.environ.get("ESG_RAG_LLM_URL", "http://localhost:11434/v1")
# The instruct build: plain qwen3:4b always reasons first (ignores /no_think and
# reasoning_effort) and spent the whole 600-token budget before answering.
LLM_MODEL = os.environ.get("ESG_RAG_LLM_MODEL", "qwen3:4b-instruct")
LLM_KEY = os.environ.get("ESG_RAG_LLM_KEY", "")
# Sized for a 4,096-token context: ~2,600 tokens of passages, a ~300-token
# prompt and up to 600 tokens of answer.
CONTEXT_CHARS = 10_400
PASSAGE_CHARS = 1_800
MAX_ANSWER_TOKENS = 600
NO_ANSWER = "The retrieved reports don't answer this."

# "Which companies…?" questions want breadth. Ranked plainly, a few companies'
# reports fill every slot (the SAF example got three Alaska Air and two American
# Airlines passages, while Darling and Green Plains, who make the fuel, ranked
# 10th and 11th), so the answer said no one else does it. For these questions
# draw a deeper pool and keep one passage per company. Hosted models take the
# eight full passages (~4k tokens); the 4k-context local model can't, so with
# it in the chain passages are shortened to fit the usual budget instead,
# which can cut a key sentence (Darling's SAF lines start ~1,000 chars in).
# Other questions are unchanged: a single-company question needs that
# company's 2nd and 3rd passages.
LIST_QUESTION = re.compile(r"^\s*(which|who)\b|\b(companies|firms)\b", re.IGNORECASE)
LIST_POOL = 24
LIST_K = 8
LIST_PER_FIRM = 1
LIST_CONTEXT_CHARS = 16_000  # hosted models only
LIST_PASSAGE_CHARS = 1_200  # with the local model in the chain

SYSTEM_PROMPT = f"""You answer questions for energy-transition researchers using ONLY the numbered passages below, taken from company sustainability reports.

Rules:
- Every sentence that states a fact ends with its source passages, like [2] or [1][3].
- Name the company and fiscal year for each fact. Quote numbers exactly, with units.
- Use no outside knowledge. If the passages do not answer the question, reply exactly: "{NO_ANSWER}"
- Be concise: at most 150 words."""

_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


@dataclass(frozen=True)
class Citation:
    n: int  # the [n] used in the answer text
    firm_name: str
    fiscal_year: int
    section: str
    page: int
    url: str  # opens the PDF at the cited page


@dataclass
class Answer:
    question: str
    text: str
    grounded: bool  # False: no valid citation, so `text` must not be presented as an answer
    citations: list[Citation]
    hits: list[Hit]
    timings: dict[str, float] = field(default_factory=dict)
    provider: str | None = None  # "<provider>:<model>" that wrote the answer, when known


def passage_header(n: int, h: Hit) -> str:
    section = " › ".join(h.section_path) or "(no section)"
    pages = f"p. {h.page_start}" if h.page_start == h.page_end else f"pp. {h.page_start}–{h.page_end}"
    return f"[{n}] {h.firm_name} · FY{h.fiscal_year} · {section} · {pages}"


def build_context(hits: list[Hit], max_chars: int = CONTEXT_CHARS, passage_chars: int = PASSAGE_CHARS) -> tuple[str, list[Hit]]:
    """Number the passages in rank order until the budget is spent; return the text and the hits used."""
    parts: list[str] = []
    used: list[Hit] = []
    size = 0
    for h in hits:
        body = h.text if len(h.text) <= passage_chars else h.text[:passage_chars].rsplit(" ", 1)[0] + " …"
        part = f"{passage_header(len(used) + 1, h)}\n{body}"
        if used and size + len(part) > max_chars:
            break
        parts.append(part)
        used.append(h)
        size += len(part) + 2
    return "\n\n".join(parts), used


def is_list_question(question: str) -> bool:
    return bool(LIST_QUESTION.search(question))


def spread_by_firm(hits: list[Hit], k: int, per_firm: int = LIST_PER_FIRM) -> list[Hit]:
    """Up to k hits in rank order, at most per_firm per company; if that leaves
    slots empty (few companies matched), fill them with the next-best hits."""
    counts: dict[str, int] = {}
    keep: set[int] = set()
    for i, h in enumerate(hits):
        if len(keep) == k:
            break
        if counts.get(h.firm_id, 0) < per_firm:
            counts[h.firm_id] = counts.get(h.firm_id, 0) + 1
            keep.add(i)
    for i in range(len(hits)):
        if len(keep) == k:
            break
        keep.add(i)
    return [h for i, h in enumerate(hits) if i in keep]


def retrieve(question: str, filters: SearchFilters | None, k: int,
             search_fn: Callable[..., list[Hit]],
             hosted_only: bool | None = None) -> tuple[list[Hit], int, int]:
    """The hits to answer from, the per-passage character limit and the context budget.

    hosted_only: no local model in the provider chain (default: read PROVIDERS)."""
    if not is_list_question(question):
        return search_fn(question, filters, k=k), PASSAGE_CHARS, CONTEXT_CHARS
    k = max(k, LIST_K)
    hits = spread_by_firm(search_fn(question, filters, k=max(k, LIST_POOL)), k)
    if hosted_only is None:
        hosted_only = all(p.name != "local" for p in PROVIDERS)
    if hosted_only:
        return hits, PASSAGE_CHARS, LIST_CONTEXT_CHARS
    return hits, LIST_PASSAGE_CHARS, CONTEXT_CHARS


def clean_citations(text: str, n_passages: int) -> tuple[str, list[int]]:
    """Drop citation numbers outside 1..n_passages; return the cleaned text and the valid numbers in order."""
    valid: list[int] = []

    def keep(m: re.Match[str]) -> str:
        nums = [int(x) for x in m.group(1).split(",") if 1 <= int(x) <= n_passages]
        for x in nums:
            if x not in valid:
                valid.append(x)
        return "".join(f"[{x}]" for x in nums)

    cleaned = _CITATION.sub(keep, text)
    return re.sub(r"[ \t]+([.,;:])", r"\1", cleaned).strip(), valid


# ---------------------------------------------------------------- LLM providers

logger = logging.getLogger(__name__)

# name -> (OpenAI-compatible base URL, model, env var holding the key)
HOSTED_PROVIDERS = {
    # gemini-flash-latest often answered "high demand" (503); flash-lite did not.
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "gemini-flash-lite-latest", "GEMINI_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "qwen/qwen3.8-27b", "GROQ_API_KEY"),
}
DEFAULT_ORDER = "gemini,groq"
# A hosted answer takes ~1 s. Waiting the local model's 300 s for a stalled
# one would make the fallback useless.
HOSTED_TIMEOUT = float(os.environ.get("ESG_RAG_LLM_TIMEOUT", "30"))


@dataclass(frozen=True)
class Provider:
    name: str
    url: str  # OpenAI-compatible base URL, no trailing slash
    model: str
    key: str = field(default="", repr=False)  # repr=False: never in logs or tracebacks
    timeout: float = 300  # read timeout per chunk, seconds

    @property
    def label(self) -> str:
        return f"{self.name}:{self.model}"


def local_provider(env: Mapping[str, str] = os.environ) -> Provider:
    return Provider(
        "local",
        env.get("ESG_RAG_LLM_URL", "http://localhost:11434/v1").rstrip("/"),
        env.get("ESG_RAG_LLM_MODEL", "qwen3:4b-instruct"),
        env.get("ESG_RAG_LLM_KEY", ""),
    )


def configured_providers(env: Mapping[str, str] = os.environ) -> list[Provider]:
    """The provider chain from ESG_RAG_LLM_ORDER, skipping hosted providers with no key."""
    out: list[Provider] = []
    for name in dict.fromkeys(x.strip().lower() for x in env.get("ESG_RAG_LLM_ORDER", DEFAULT_ORDER).split(",")):
        if not name:
            continue
        if name == "local":
            out.append(local_provider(env))
            continue
        if name not in HOSTED_PROVIDERS:
            raise ValueError(f"unknown LLM provider {name!r} in ESG_RAG_LLM_ORDER (known: {', '.join(HOSTED_PROVIDERS)}, local)")
        url, model, key_var = HOSTED_PROVIDERS[name]
        key = env.get(key_var, "")
        if key:
            up = name.upper()
            out.append(Provider(
                name,
                env.get(f"ESG_RAG_{up}_URL", url).rstrip("/"),
                env.get(f"ESG_RAG_{up}_MODEL", model),
                key,
                float(env.get("ESG_RAG_LLM_TIMEOUT", HOSTED_TIMEOUT)),
            ))
    return out or [local_provider(env)]


def chain_label(providers: list[Provider]) -> str:
    """For /api/health and the query log. A local-only chain is just the model name, as before."""
    if len(providers) == 1 and providers[0].name == "local":
        return providers[0].model
    return " > ".join(p.label for p in providers)


PROVIDERS = configured_providers()
LLM_LABEL = chain_label(PROVIDERS)


class StreamError(RuntimeError):
    """The provider sent an error object inside a 200 stream."""


class LLMUnavailable(RuntimeError):
    """Every provider in the chain failed with a fallback-worthy error."""


def should_fall_back(e: Exception) -> bool:
    if isinstance(e, httpx.HTTPStatusError):
        return e.response.status_code == 429 or e.response.status_code >= 500
    # TransportError covers connect/read/write errors and every timeout.
    return isinstance(e, (httpx.TransportError, StreamError))


def short_reason(e: Exception) -> str:
    if isinstance(e, httpx.HTTPStatusError):
        return f"HTTP {e.response.status_code}"
    if isinstance(e, httpx.TimeoutException):
        return "timed out"
    return type(e).__name__


def _headers(p: Provider) -> dict[str, str]:
    return {"Authorization": f"Bearer {p.key}"} if p.key else {}


def _body(p: Provider, system: str, user: str, stream: bool) -> dict[str, object]:
    body: dict[str, object] = {
        "model": p.model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": 0.1,
        "max_tokens": MAX_ANSWER_TOKENS,
    }
    return body | ({"stream": True} if stream else {})


def chat_once(p: Provider, system: str, user: str) -> str:
    resp = httpx.post(f"{p.url}/chat/completions", headers=_headers(p), timeout=httpx.Timeout(p.timeout, connect=5),
                      json=_body(p, system, user, stream=False))
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"] or ""


def stream_once(p: Provider, system: str, user: str) -> Iterator[str]:
    """One provider, stream=true: yields content deltas as they arrive."""
    with httpx.stream(
        "POST",
        f"{p.url}/chat/completions",
        headers=_headers(p),
        # Long read timeout is per chunk, not total: a stalled model fails in
        # minutes, a slow but steady one does not.
        timeout=httpx.Timeout(p.timeout, connect=5),
        json=_body(p, system, user, stream=True),
    ) as resp:
        if resp.is_error:
            resp.read()  # body holds the server's reason; raise_for_status needs it loaded
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line.startswith("data:"):
                continue  # blank keep-alives and SSE comments
            data = line[5:].strip()
            if data == "[DONE]":
                return
            event = json.loads(data)
            # Gemini's OpenAI layer can send an error (sometimes as a JSON list) with status 200.
            if isinstance(event, list) or "error" in event:
                raise StreamError(f"{p.name} stream error: {str(event)[:200]}")
            choices = event.get("choices") or []
            delta = (choices[0].get("delta") or {}).get("content") if choices else None
            if delta:
                yield delta


def chat(system: str, user: str, providers: list[Provider] | None = None,
         chat_fn: Callable[[Provider, str, str], str] = chat_once) -> str:
    """One completion from the first provider in the chain that answers."""
    chain = providers or PROVIDERS
    errors: list[str] = []
    for p in chain:
        try:
            text = chat_fn(p, system, user)
        except Exception as e:
            if len(chain) == 1 or not should_fall_back(e):
                raise
            errors.append(f"{p.name}: {short_reason(e)}")
            logger.warning("LLM %s failed (%s); trying the next provider", p.label, short_reason(e))
            if len(errors) == len(chain):
                raise LLMUnavailable("all LLM providers failed: " + "; ".join(errors)) from e
            continue
        logger.info("answered by %s", p.label)
        return text
    raise AssertionError("unreachable")


class ChainStream:
    """Content deltas from the first provider that starts answering.

    `provider` and `fallbacks` (providers that failed first) are set once one
    starts. A provider that fails after its first token is not replaced: the
    error propagates, as a mid-answer switch would splice two answers.
    """

    def __init__(self, providers: Iterable[Provider], system: str, user: str,
                 stream_fn: Callable[[Provider, str, str], Iterator[str]] = stream_once) -> None:
        self.provider: Provider | None = None
        self.fallbacks = 0
        self._gen = self._run(list(providers), system, user, stream_fn)

    def __iter__(self) -> "ChainStream":
        return self

    def __next__(self) -> str:
        return next(self._gen)

    def close(self) -> None:
        self._gen.close()

    def _run(self, chain: list[Provider], system: str, user: str,
             stream_fn: Callable[[Provider, str, str], Iterator[str]]) -> Iterator[str]:
        errors: list[str] = []
        for p in chain:
            deltas = stream_fn(p, system, user)
            try:
                try:
                    first: str | None = next(deltas)
                except StopIteration:
                    first = None  # an empty answer is still an answer; finalize() refuses it
                except Exception as e:
                    if len(chain) == 1 or not should_fall_back(e):
                        raise
                    errors.append(f"{p.name}: {short_reason(e)}")
                    logger.warning("LLM %s failed (%s); trying the next provider", p.label, short_reason(e))
                    if len(errors) == len(chain):
                        raise LLMUnavailable("all LLM providers failed: " + "; ".join(errors)) from e
                    self.fallbacks += 1
                    continue
                self.provider = p
                logger.info("answering with %s (after %d fallbacks)", p.label, self.fallbacks)
                if first is not None:
                    yield first
                    yield from deltas
                return
            finally:
                close = getattr(deltas, "close", None)
                if close is not None:
                    close()


def chat_stream(system: str, user: str) -> ChainStream:
    """chat() with stream=true over the configured chain: yields content deltas as they arrive."""
    return ChainStream(PROVIDERS, system, user)


def finalize(question: str, raw: str, used: list[Hit], timings: dict[str, float]) -> Answer:
    """Validate raw model output against the passages it was given."""
    # Reasoning models may still emit a <think> block; it is never part of the answer.
    text, cited = clean_citations(_THINK.sub("", raw).strip(), len(used))
    if NO_ANSWER.rstrip(".") in text or not cited:
        return Answer(question, NO_ANSWER, False, [], used, timings)
    citations = [
        Citation(
            n=n,
            firm_name=used[n - 1].firm_name,
            fiscal_year=used[n - 1].fiscal_year,
            section=" › ".join(used[n - 1].section_path),
            page=used[n - 1].page_start,
            url=f"{used[n - 1].url}#page={used[n - 1].page_start}",
        )
        for n in cited
    ]
    return Answer(question, text, True, citations, used, timings)


def answer(
    question: str,
    filters: SearchFilters | None = None,
    k: int = 6,
    search_fn: Callable[..., list[Hit]] | None = None,
    llm_fn: Callable[[str, str], str] = chat,
) -> Answer:
    if search_fn is None:
        from esg_rag.search import search as search_fn  # deferred: opens Postgres and loads models

    timings: dict[str, float] = {}
    t = time.perf_counter()
    hits, passage_chars, max_chars = retrieve(question, filters, k, search_fn)
    timings["search_ms"] = (time.perf_counter() - t) * 1000
    if not hits:
        return Answer(question, NO_ANSWER, False, [], [], timings)

    context, used = build_context(hits, max_chars=max_chars, passage_chars=passage_chars)
    t = time.perf_counter()
    raw = llm_fn(SYSTEM_PROMPT, user_prompt(context, question))
    timings["llm_ms"] = (time.perf_counter() - t) * 1000
    return finalize(question, raw, used, timings)


def user_prompt(context: str, question: str) -> str:
    return f"Passages:\n\n{context}\n\nQuestion: {question}"


@dataclass(frozen=True)
class Passages:
    """Stream event: the numbered passages the model will see ([n] = index + 1)."""

    hits: list[Hit]
    search_ms: float


@dataclass(frozen=True)
class Token:
    """Stream event: raw, unvalidated model output."""

    text: str


@dataclass(frozen=True)
class Done:
    """Stream event: the validated result; replaces everything streamed before it."""

    answer: Answer


def answer_stream(
    question: str,
    filters: SearchFilters | None = None,
    k: int = 6,
    search_fn: Callable[..., list[Hit]] | None = None,
    stream_fn: Callable[[str, str], Iterator[str]] = chat_stream,
) -> Iterator[Passages | Token | Done]:
    """answer(), yielding Passages, then Token deltas, then Done. Exceptions propagate to the caller."""
    if search_fn is None:
        from esg_rag.search import search as search_fn  # deferred: opens Postgres and loads models

    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    hits, passage_chars, max_chars = retrieve(question, filters, k, search_fn)
    timings["search_ms"] = (time.perf_counter() - t0) * 1000
    context, used = build_context(hits, max_chars=max_chars, passage_chars=passage_chars) if hits else ("", [])
    yield Passages(used, timings["search_ms"])
    if not used:
        timings["total_ms"] = (time.perf_counter() - t0) * 1000
        yield Done(Answer(question, NO_ANSWER, False, [], [], timings))
        return

    parts: list[str] = []
    t = time.perf_counter()
    deltas = stream_fn(SYSTEM_PROMPT, user_prompt(context, question))
    try:
        for delta in deltas:
            if not parts:
                timings["first_token_ms"] = (time.perf_counter() - t) * 1000
            parts.append(delta)
            yield Token(delta)
    finally:
        # If our caller stops early, close the LLM stream now rather than at GC.
        close = getattr(deltas, "close", None)
        if close is not None:
            close()
    timings["llm_ms"] = (time.perf_counter() - t) * 1000
    timings["total_ms"] = (time.perf_counter() - t0) * 1000
    provider = getattr(deltas, "provider", None)
    if provider is not None:
        # Timings are numbers by contract; the name is logged by ChainStream and
        # is the chain's entry at this index (0 = primary).
        timings["llm_fallbacks"] = float(deltas.fallbacks)
    result = finalize(question, "".join(parts), used, timings)
    result.provider = provider.label if provider is not None else None
    yield Done(result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question")
    parser.add_argument("--year", type=int, action="append", dest="years")
    parser.add_argument("--firm", action="append", dest="firms")
    parser.add_argument("--index", action="append", dest="indexes")
    parser.add_argument("-k", type=int, default=6)
    args = parser.parse_args()
    filters = SearchFilters(
        fiscal_years=tuple(args.years) if args.years else None,
        firm_ids=tuple(args.firms) if args.firms else None,
        sp_indexes=tuple(args.indexes) if args.indexes else None,
    )
    result = answer(args.question, filters, k=args.k)
    print(result.text if result.grounded else f"{NO_ANSWER} Closest passages:")
    print()
    for c in result.citations:
        print(f"[{c.n}] {c.firm_name} · FY{c.fiscal_year} · {c.section} · p. {c.page}\n    {c.url}")
    if not result.grounded:
        for i, h in enumerate(result.hits, 1):
            print(f"  {passage_header(i, h)}")
    print(f"\nsearch {result.timings.get('search_ms', 0):.0f} ms · LLM {result.timings.get('llm_ms', 0):.0f} ms")


if __name__ == "__main__":
    main()
