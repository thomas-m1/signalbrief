import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from pydantic import BaseModel

from signalbrief import obs
from signalbrief.llm import LLM, StructuredOutputError, TokenCounter


class FakeResponse:
    def __init__(self, usage=None, content=""):
        self.usage_metadata = usage or {}
        self.content = content


def test_counter_starts_at_zero():
    c = TokenCounter()
    assert c.input_tokens == 0
    assert c.output_tokens == 0


def test_counter_accumulates_across_calls():
    c = TokenCounter()
    c.add(FakeResponse({"input_tokens": 10, "output_tokens": 5}))
    c.add(FakeResponse({"input_tokens": 3, "output_tokens": 2}))
    assert c.input_tokens == 13
    assert c.output_tokens == 7


def test_counter_tolerates_response_without_usage():
    # Never let missing usage metadata crash a pipeline run.
    c = TokenCounter()
    c.add(object())
    assert c.input_tokens == 0


def test_counter_tolerates_none_usage_values():
    c = TokenCounter()
    c.add(FakeResponse({"input_tokens": None, "output_tokens": None}))
    assert c.input_tokens == 0


def test_counter_tolerates_none_response():
    c = TokenCounter()
    c.add(None)
    assert c.input_tokens == 0


def test_add_returns_the_delta_it_just_added():
    # The running totals stay the single source of truth for RunMetrics; the
    # return value exists so the span for THIS call can carry its own usage
    # without a second, divergent read of usage_metadata.
    c = TokenCounter()
    assert c.add(FakeResponse({"input_tokens": 120, "output_tokens": 34})) == (120, 34)
    assert c.add(FakeResponse({"input_tokens": 120, "output_tokens": 34})) == (120, 34)
    assert (c.input_tokens, c.output_tokens) == (240, 68)


def test_add_delta_is_zero_when_usage_is_missing():
    c = TokenCounter()
    assert c.add(object()) == (0, 0)


def test_counter_is_thread_safe_under_contention():
    # Extraction runs articles concurrently and `+=` is not
    # atomic, so an unsynchronised counter would silently under-count the
    # tokens the eval harness reports as cost.
    from concurrent.futures import ThreadPoolExecutor

    counter = TokenCounter()
    response = FakeResponse({"input_tokens": 1, "output_tokens": 1})

    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(lambda _: counter.add(response), range(4_000)))

    assert counter.input_tokens == 4_000
    assert counter.output_tokens == 4_000


class Ping(BaseModel):
    company: str
    year: int


class FakeChat:
    """Returns each result in order, one per .invoke() call.

    Mirrors the plain-JSON path structured() now uses: no
    with_structured_output(), just .invoke() -> a response with .content
    (JSON text) and .usage_metadata.
    """

    def __init__(self, results):
        self._results = list(results)
        self.calls = 0
        self.last_messages = None

    def invoke(self, messages):
        self.calls += 1
        self.last_messages = messages
        result = self._results[min(self.calls, len(self._results)) - 1]
        if isinstance(result, Exception):
            raise result
        return result


def fake_response(content, input_tokens=1, output_tokens=1):
    return FakeResponse({"input_tokens": input_tokens, "output_tokens": output_tokens},
                        content=content)


def make_llm(monkeypatch, chat):
    monkeypatch.setenv("NEBIUS_API_KEY", "test-key")
    llm = LLM()
    llm._chat = chat
    return llm


class TestStructuredJsonParsing:
    # Real behavior measured live: with_structured_output()/tool-calling
    # fails DETERMINISTICALLY (0/5, not intermittently) for certain entity
    # names -- LangChain, Anthropic, even the plain word "Microsoft" -- with
    # finish_reason="stop" and no tool call at all. No prompt rewording fixed
    # it; asking for plain JSON text and parsing it manually did (20/20
    # across the worst offenders). structured() no longer uses tool-calling
    # at all. Measured 2026-07-31.

    def test_succeeds_on_first_try_without_retrying(self, monkeypatch):
        chat = FakeChat([fake_response('{"company": "X", "year": 1}')])
        llm = make_llm(monkeypatch, chat)
        out = llm.structured(Ping, "sys", "user")
        assert out == Ping(company="X", year=1)
        assert chat.calls == 1

    def test_strips_markdown_code_fence(self, monkeypatch):
        # Models sometimes wrap JSON in ```json ... ``` despite instructions
        # not to; this must not be treated as a parse failure.
        chat = FakeChat([fake_response('```json\n{"company": "X", "year": 1}\n```')])
        llm = make_llm(monkeypatch, chat)
        assert llm.structured(Ping, "sys", "user") == Ping(company="X", year=1)

    def test_strips_bare_code_fence_without_language_tag(self, monkeypatch):
        chat = FakeChat([fake_response('```\n{"company": "X", "year": 1}\n```')])
        llm = make_llm(monkeypatch, chat)
        assert llm.structured(Ping, "sys", "user") == Ping(company="X", year=1)

    def test_retries_after_invalid_json_then_succeeds(self, monkeypatch):
        chat = FakeChat([
            fake_response("not json at all"),
            fake_response('{"company": "Anthropic", "year": 2021}'),
        ])
        llm = make_llm(monkeypatch, chat)
        out = llm.structured(Ping, "sys", "user")
        assert out == Ping(company="Anthropic", year=2021)
        assert chat.calls == 2

    def test_retries_after_schema_mismatch_then_succeeds(self, monkeypatch):
        chat = FakeChat([
            fake_response('{"wrong_field": "oops"}'),
            fake_response('{"company": "X", "year": 1}'),
        ])
        llm = make_llm(monkeypatch, chat)
        assert llm.structured(Ping, "sys", "user") == Ping(company="X", year=1)

    def test_raises_structured_output_error_never_reached_when_last_error_set(self, monkeypatch):
        # After exhausting retries on parse failures, the last parse
        # exception is what surfaces, not a generic StructuredOutputError --
        # that error is reserved for the (practically unreachable) case of
        # exhausting retries with no error and no success at all.
        chat = FakeChat([fake_response("not json") for _ in range(3)])
        llm = make_llm(monkeypatch, chat)
        with pytest.raises(Exception):  # noqa: B017 - json.JSONDecodeError or ValidationError
            llm.structured(Ping, "sys", "user")
        assert chat.calls == 3

    def test_counts_tokens_from_every_attempt_including_failed_ones(self, monkeypatch):
        chat = FakeChat([
            fake_response("not json", 10, 5),
            fake_response('{"company": "X", "year": 1}', 10, 5),
        ])
        llm = make_llm(monkeypatch, chat)
        llm.structured(Ping, "sys", "user")
        assert llm.counter.input_tokens == 20
        assert llm.counter.output_tokens == 10

    def test_retries_on_exception_then_succeeds(self, monkeypatch):
        monkeypatch.setattr("signalbrief.llm.time.sleep", lambda s: None)
        chat = FakeChat([
            RuntimeError("transient"),
            fake_response('{"company": "X", "year": 1}'),
        ])
        llm = make_llm(monkeypatch, chat)
        out = llm.structured(Ping, "sys", "user")
        assert out == Ping(company="X", year=1)

    def test_reraises_the_last_exception_after_exhausting_retries(self, monkeypatch):
        monkeypatch.setattr("signalbrief.llm.time.sleep", lambda s: None)
        chat = FakeChat([RuntimeError("still down")] * 3)
        llm = make_llm(monkeypatch, chat)
        with pytest.raises(RuntimeError, match="still down"):
            llm.structured(Ping, "sys", "user")

    def test_system_prompt_embeds_the_schema(self, monkeypatch):
        # The model needs the shape spelled out since there is no tool
        # binding to enforce it anymore.
        chat = FakeChat([fake_response('{"company": "X", "year": 1}')])
        llm = make_llm(monkeypatch, chat)
        llm.structured(Ping, "sys", "user")
        system_message = chat.last_messages[0]["content"]
        assert "company" in system_message
        assert "year" in system_message


class TestStructuredCallSpan:
    def test_emits_a_genai_span(self, monkeypatch):
        memory = InMemorySpanExporter()
        obs.setup_tracing(extra_exporters=[memory])
        chat = FakeChat([fake_response('{"company": "X", "year": 1}', 120, 34)])
        llm = make_llm(monkeypatch, chat)
        try:
            out = llm.structured(Ping, "sys", "user")
            (span,) = memory.get_finished_spans()
        finally:
            obs.reset_tracing()

        assert out == Ping(company="X", year=1)
        # Span name follows the GenAI convention "{operation} {model}", which
        # is what backends group by.
        assert span.name == f"chat {llm.model_name}"
        assert span.attributes[obs.GEN_AI_OPERATION_NAME] == "chat"
        assert span.attributes[obs.GEN_AI_PROVIDER_NAME] == "nebius"
        assert span.attributes[obs.GEN_AI_REQUEST_MODEL] == llm.model_name
        assert span.attributes[obs.GEN_AI_RESPONSE_MODEL] == llm.model_name
        assert span.attributes[obs.GEN_AI_USAGE_INPUT_TOKENS] == 120
        assert span.attributes[obs.GEN_AI_USAGE_OUTPUT_TOKENS] == 34
        assert span.attributes["signalbrief.schema"] == "Ping"
        assert span.attributes["signalbrief.attempts"] == 1

    def test_retries_are_span_events_not_extra_spans(self, monkeypatch):
        # One logical model call is one span. Three sibling spans would read
        # as three separate invocations to anyone looking at the tree.
        memory = InMemorySpanExporter()
        obs.setup_tracing(extra_exporters=[memory])
        chat = FakeChat([
            fake_response("not json"),
            fake_response('{"company": "X", "year": 1}', 5, 2),
        ])
        llm = make_llm(monkeypatch, chat)
        try:
            llm.structured(Ping, "sys", "user")
            (span,) = memory.get_finished_spans()
        finally:
            obs.reset_tracing()

        assert span.attributes["signalbrief.attempts"] == 2
        assert [event.name for event in span.events] == ["retry"]

    def test_exhausted_retries_mark_the_span_as_error(self, monkeypatch):
        monkeypatch.setattr("signalbrief.llm.time.sleep", lambda s: None)
        memory = InMemorySpanExporter()
        obs.setup_tracing(extra_exporters=[memory])
        chat = FakeChat([RuntimeError("still down")] * 3)
        llm = make_llm(monkeypatch, chat)
        try:
            with pytest.raises(RuntimeError, match="still down"):
                llm.structured(Ping, "sys", "user")
            (span,) = memory.get_finished_spans()
        finally:
            obs.reset_tracing()

        assert span.status.status_code.name == "ERROR"
        # "exception" is the span context manager's own auto-recorded event
        # for the exception that propagated past it -- not one this code adds.
        assert [event.name for event in span.events] == [
            "retry", "retry", "retry", "exception",
        ]
