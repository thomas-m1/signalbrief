from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from signalbrief import obs
from signalbrief.tavily import (
    FixtureTavilyClient, LiveTavilyClient, RecordingTavilyClient,
    load_fixture, save_fixture,
)

FIXTURE = {
    "planned_queries": ["q1"],
    "search_responses": {
        "q1": {"results": [{"url": "https://ex.com/a", "title": "T",
                            "content": "c", "score": 0.9}]}
    },
    "extract_responses": {"https://ex.com/a": {"raw_content": "full text"}},
}


class StubInner:
    def search(self, query, **kwargs):
        return {"results": [{"url": "https://ex.com/a", "title": "T",
                             "content": "c", "score": 0.9}]}

    def extract(self, urls):
        return {"results": [{"url": u, "raw_content": "body"} for u in urls]}


class TestFixtureClient:
    def test_search_replays(self):
        client = FixtureTavilyClient(FIXTURE)
        assert client.search("q1")["results"][0]["url"] == "https://ex.com/a"

    def test_extract_replays(self):
        client = FixtureTavilyClient(FIXTURE)
        result = client.extract(["https://ex.com/a"])
        assert result["results"][0]["raw_content"] == "full text"

    def test_search_miss_is_recorded_not_raised(self):
        # A raised miss would abort an eval run; a recorded miss lets the run
        # finish and surfaces the gap in the metrics.
        client = FixtureTavilyClient(FIXTURE)
        assert client.search("unknown query") == {"results": []}
        assert "unknown query" in client.misses

    def test_extract_miss_is_recorded_not_raised(self):
        client = FixtureTavilyClient(FIXTURE)
        result = client.extract(["https://ex.com/missing"])
        assert result["results"] == []
        assert "https://ex.com/missing" in client.misses

    def test_exposes_frozen_planned_queries(self):
        assert FixtureTavilyClient(FIXTURE).planned_queries == ["q1"]

    def test_extract_backfills_url_when_absent(self):
        client = FixtureTavilyClient(
            {"extract_responses": {"https://ex.com/a": {"raw_content": "x"}}}
        )
        assert client.extract(["https://ex.com/a"])["results"][0]["url"] == "https://ex.com/a"

    def test_extract_matches_a_canonically_equal_url(self):
        # Recorded under the response's URL; requested with the search
        # result's URL. Tavily may follow a redirect or strip tracking
        # params, so the two differ in exactly the ways canonicalize_url
        # exists to absorb. An exact-string lookup would report "no content
        # returned" for an article whose text is right there.
        fixture = {
            "extract_responses": {
                "https://www.reuters.com/tech/a?utm_source=newsletter": {
                    "url": "https://www.reuters.com/tech/a?utm_source=newsletter",
                    "raw_content": "full article text",
                }
            }
        }
        client = FixtureTavilyClient(fixture)

        response = client.extract(["https://reuters.com/tech/a/"])

        assert client.misses == []
        assert len(response["results"]) == 1
        assert response["results"][0]["raw_content"] == "full article text"

    def test_extract_still_records_a_genuine_miss(self):
        client = FixtureTavilyClient({"extract_responses": {}})

        response = client.extract(["https://reuters.com/tech/a"])

        assert client.misses == ["https://reuters.com/tech/a"]
        assert response["results"] == []


class TestRecordingClient:
    def test_captures_queries_and_responses(self):
        client = RecordingTavilyClient(StubInner())
        client.search("q1")
        client.extract(["https://ex.com/a"])
        assert client.recorded["planned_queries"] == ["q1"]
        assert "q1" in client.recorded["search_responses"]
        assert "https://ex.com/a" in client.recorded["extract_responses"]

    def test_does_not_duplicate_repeated_queries(self):
        client = RecordingTavilyClient(StubInner())
        client.search("q1")
        client.search("q1")
        assert client.recorded["planned_queries"] == ["q1"]

    def test_passes_response_through_unchanged(self):
        client = RecordingTavilyClient(StubInner())
        assert client.search("q1")["results"][0]["score"] == 0.9


def test_fixture_roundtrip_on_disk(tmp_path):
    path = tmp_path / "nested" / "f.json"
    save_fixture(path, FIXTURE)
    assert load_fixture(path)["planned_queries"] == ["q1"]


def test_recorded_fixture_replays_in_the_fixture_client():
    # The capture -> replay loop the eval harness depends on.
    recorder = RecordingTavilyClient(StubInner())
    recorder.search("q1")
    recorder.extract(["https://ex.com/a"])
    replayed = FixtureTavilyClient(recorder.recorded)
    assert replayed.search("q1")["results"][0]["url"] == "https://ex.com/a"
    assert replayed.extract(["https://ex.com/a"])["results"][0]["raw_content"] == "body"
    assert replayed.misses == []


class TestSpans:
    def test_fixture_search_emits_a_span_with_result_count(self):
        memory = InMemorySpanExporter()
        obs.setup_tracing(extra_exporters=[memory])
        client = FixtureTavilyClient(FIXTURE)
        try:
            client.search("q1")
            (span,) = memory.get_finished_spans()
        finally:
            obs.reset_tracing()

        assert span.name == "tavily.search"
        assert span.attributes["tavily.endpoint"] == "/search"
        assert span.attributes["tavily.query"] == "q1"
        assert span.attributes["tavily.results_count"] == 1
        # Eval runs replay from disk; the trace has to say so, or a fixture
        # run and a live run produce indistinguishable trees.
        assert span.attributes["tavily.fixture"] is True
        assert span.attributes["tavily.miss"] is False

    def test_fixture_miss_is_visible_in_the_span(self):
        memory = InMemorySpanExporter()
        obs.setup_tracing(extra_exporters=[memory])
        client = FixtureTavilyClient(FIXTURE)
        try:
            client.search("not captured")
            (span,) = memory.get_finished_spans()
        finally:
            obs.reset_tracing()

        assert span.attributes["tavily.miss"] is True
        assert span.attributes["tavily.results_count"] == 0

    def test_fixture_extract_reports_chars_returned(self):
        memory = InMemorySpanExporter()
        obs.setup_tracing(extra_exporters=[memory])
        client = FixtureTavilyClient(FIXTURE)
        try:
            client.extract(["https://ex.com/a", "https://ex.com/missing"])
            (span,) = memory.get_finished_spans()
        finally:
            obs.reset_tracing()

        assert span.name == "tavily.extract"
        assert span.attributes["tavily.urls_count"] == 2
        assert span.attributes["tavily.results_count"] == 1
        assert span.attributes["tavily.chars_returned"] == len("full text")
        assert span.attributes["tavily.miss"] is True

    def test_live_search_span_carries_the_session_id(self):
        # This attribute IS the join key: X-Session-Id in Tavily's usage
        # logs, run_id in the brief, and this value in the trace are one id.
        memory = InMemorySpanExporter()
        obs.setup_tracing(extra_exporters=[memory])

        client = LiveTavilyClient.__new__(LiveTavilyClient)  # no network, no key
        client.session_id = "abc123def456"
        client._max_retries = 1
        client._client = type("C", (), {
            "search": lambda self, query, **kw: {"results": [{"url": "u"}]}
        })()

        try:
            client.search("anthropic funding", topic="news",
                          search_depth="basic")
            (span,) = memory.get_finished_spans()
        finally:
            obs.reset_tracing()

        assert span.attributes["tavily.session_id"] == "abc123def456"
        assert span.attributes["tavily.topic"] == "news"
        assert span.attributes["tavily.search_depth"] == "basic"
        assert span.attributes["tavily.latency_ms"] >= 0
        assert span.attributes["tavily.fixture"] is False

    def test_live_extract_span_reports_chars_returned(self):
        memory = InMemorySpanExporter()
        obs.setup_tracing(extra_exporters=[memory])

        client = LiveTavilyClient.__new__(LiveTavilyClient)
        client.session_id = "abc123"
        client._max_retries = 1
        client._client = type("C", (), {
            "extract": lambda self, urls: {
                "results": [{"url": u, "raw_content": "x" * 10} for u in urls]
            }
        })()

        try:
            client.extract(["https://a.com", "https://b.com"])
            (span,) = memory.get_finished_spans()
        finally:
            obs.reset_tracing()

        assert span.attributes["tavily.urls_count"] == 2
        assert span.attributes["tavily.results_count"] == 2
        assert span.attributes["tavily.chars_returned"] == 20

    def test_recording_client_does_not_double_span(self):
        # RecordingTavilyClient wraps a live client that already opens a
        # span; wrapping it again would report every call twice.
        memory = InMemorySpanExporter()
        obs.setup_tracing(extra_exporters=[memory])
        client = RecordingTavilyClient(StubInner())
        try:
            client.search("q1")
            spans = memory.get_finished_spans()
        finally:
            obs.reset_tracing()

        assert spans == ()
