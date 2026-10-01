from datetime import datetime, timezone

from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from signalbrief import obs
from signalbrief.config import Config
from signalbrief.run import StageFlags, run_once
from signalbrief.state import StateStore
from signalbrief.tavily import FixtureTavilyClient

NOW = datetime(2026, 7, 31, 12, 0, tzinfo=timezone.utc)

FIXTURE = {
    "planned_queries": ["anthropic funding"],
    "search_responses": {
        "anthropic funding": {"results": [
            {"url": "https://a.com/1", "title": "Anthropic raises 2B",
             "content": "c", "score": 0.9, "published_date": "2026-07-28"},
        ]},
    },
    "extract_responses": {
        "https://a.com/1": {"raw_content": "Anthropic raised $2B on 2026-07-28."},
    },
}


class StubLLM:
    """Returns one event for extraction, and supports every prose claim."""

    def __init__(self):
        self.calls = 0

    def structured(self, schema, system, user):
        self.calls += 1
        name = schema.__name__
        if name == "ExtractedEvents":
            return schema(events=[{
                "entity": "Anthropic", "event_type": "funding",
                "headline": "Anthropic raises 2B",
                "announcement_date": "2026-07-28", "event_date": "2026-07-28",
                "date_precision": "day", "event_status": "completed",
                "amount": "$2B", "claim": "Anthropic raised $2B",
                "evidence_quote": "Anthropic raised $2B on 2026-07-28.",
                "materiality": 0.9, "is_background": False,
            }])
        if name == "ProseJudgment":
            return schema(supported=True, reason="stated in the article")
        raise AssertionError(f"unexpected schema {name}")


def cfg():
    return Config(name="t", watchlist=["Anthropic"], lens="funding")


def run(state, stages=None, llm=None, run_id=None):
    return run_once(cfg(), FixtureTavilyClient(FIXTURE), llm or StubLLM(),
                    state, now=NOW, frozen_queries=["anthropic funding"],
                    stages=stages, run_id=run_id)


def _tree_names(spans):
    """Map every span to its parent's name, so shape can be asserted."""
    by_id = {s.context.span_id: s for s in spans}
    return [
        (s.name, by_id[s.parent.span_id].name if s.parent else None)
        for s in spans
    ]


class TestRunOnce:
    def test_produces_a_brief_with_the_extracted_event(self, tmp_path):
        brief, store = run(StateStore(tmp_path / "s.json"))
        assert len(brief.new_events) == 1
        assert brief.new_events[0].entity == "Anthropic"

    def test_frozen_queries_bypass_the_planning_call(self, tmp_path):
        # The eval harness holds retrieval constant this way.
        llm = StubLLM()
        run(StateStore(tmp_path / "s.json"), llm=llm)
        assert llm.calls == 2  # one extraction, one judge -- no planning call

    def test_returns_the_evidence_store_for_rendering_citations(self, tmp_path):
        _, store = run(StateStore(tmp_path / "s.json"))
        assert store.get("E1").source.url == "https://a.com/1"

    def test_populates_run_metrics(self, tmp_path):
        brief, _ = run(StateStore(tmp_path / "s.json"))
        m = brief.metrics
        assert m.articles_retrieved == 1
        assert m.articles_extracted == 1
        assert m.events_before_cluster == 1
        assert m.events_after_cluster == 1
        assert m.events_new == 1
        assert m.input_tokens >= 0

    def test_a_second_run_suppresses_the_first_runs_events(self, tmp_path):
        # THE CENTRAL CHECK, as a test. This is the tracker's entire promise.
        state = StateStore(tmp_path / "s.json")
        first, _ = run(state)
        assert len(first.new_events) == 1

        second, _ = run(state)
        assert second.new_events == []
        assert second.suppressed_count == 1

    def test_verification_runs_and_is_attached(self, tmp_path):
        brief, _ = run(StateStore(tmp_path / "s.json"))
        assert brief.new_events[0].verification is not None
        assert brief.new_events[0].verification.status == "supported"

    def test_novelty_can_be_disabled_for_the_baseline(self, tmp_path):
        # The naive baseline is a flag, not a fork.
        state = StateStore(tmp_path / "s.json")
        flags = StageFlags(novelty=False)
        run(state, stages=flags)
        second, _ = run(state, stages=flags)
        assert len(second.new_events) == 1  # nothing suppressed

    def test_verify_can_be_disabled_for_the_baseline(self, tmp_path):
        brief, _ = run(StateStore(tmp_path / "s.json"),
                       stages=StageFlags(verify=False))
        assert brief.new_events[0].verification is None

    def test_materiality_floor_drops_and_counts_low_events(self, tmp_path):
        class LowMaterialityLLM(StubLLM):
            def structured(self, schema, system, user):
                result = super().structured(schema, system, user)
                if schema.__name__ == "ExtractedEvents":
                    result.events[0].materiality = 0.05
                return result

        brief, _ = run(StateStore(tmp_path / "s.json"), llm=LowMaterialityLLM())
        assert brief.new_events == []
        assert brief.metrics.events_below_floor == 1

    def test_a_fixture_miss_degrades_rather_than_raising(self, tmp_path):
        brief, _ = run_once(cfg(), FixtureTavilyClient({}), StubLLM(),
                            StateStore(tmp_path / "s.json"), now=NOW,
                            frozen_queries=["nothing matches"])
        assert brief.degraded
        assert brief.new_events == []

    def test_run_id_and_generated_at_are_set(self, tmp_path):
        brief, _ = run(StateStore(tmp_path / "s.json"))
        assert brief.run_id
        assert brief.generated_at == NOW
        assert brief.config_name == "t"


class TestSpans:
    def test_run_emits_the_stage_span_tree(self, tmp_path):
        memory = InMemorySpanExporter()
        obs.setup_tracing(extra_exporters=[memory])
        try:
            run(StateStore(tmp_path / "s.json"))
            spans = memory.get_finished_spans()
        finally:
            obs.reset_tracing()

        pairs = _tree_names(spans)
        names = {name for name, _ in pairs}
        # No "render": render_brief is called by the CLI, not run_once, so
        # run_once cannot honestly time it -- that span belongs to the CLI.
        assert {"signalbrief.run", "plan", "retrieve", "dedup", "extract",
                "event_extract", "recency", "cluster", "verify",
                "novelty"} <= names

        roots = [name for name, parent in pairs if parent is None]
        assert roots == ["signalbrief.run"], f"expected one root, got {roots}"

        for stage in ("plan", "retrieve", "dedup", "extract", "event_extract",
                      "recency", "cluster", "verify", "novelty"):
            assert (stage, "signalbrief.run") in pairs

    def test_per_article_spans_are_children_of_event_extract(self, tmp_path):
        # The propagation test that matters. Without in_current_context these
        # spans export with parent=None and the whole subtree leaves the
        # trace -- verified against a 3-worker pool.
        memory = InMemorySpanExporter()
        obs.setup_tracing(extra_exporters=[memory])
        try:
            run(StateStore(tmp_path / "s.json"))
            spans = memory.get_finished_spans()
        finally:
            obs.reset_tracing()

        pairs = _tree_names(spans)
        articles = [p for p in pairs if p[0] == "event_extract.article"]
        assert articles, "no per-article spans were emitted"
        assert all(parent == "event_extract" for _, parent in articles)

    def test_search_spans_stay_under_retrieve(self, tmp_path):
        # Same failure mode, different pool: retrieve's workers do not open
        # a span themselves, but tavily.search opens inside them.
        memory = InMemorySpanExporter()
        obs.setup_tracing(extra_exporters=[memory])
        try:
            run(StateStore(tmp_path / "s.json"))
            spans = memory.get_finished_spans()
        finally:
            obs.reset_tracing()

        pairs = _tree_names(spans)
        searches = [p for p in pairs if p[0] == "tavily.search"]
        assert searches, "no tavily.search spans were emitted"
        assert all(parent == "retrieve" for _, parent in searches)

    def test_verify_event_spans_are_children_of_verify(self, tmp_path):
        memory = InMemorySpanExporter()
        obs.setup_tracing(extra_exporters=[memory])
        try:
            run(StateStore(tmp_path / "s.json"))
            spans = memory.get_finished_spans()
        finally:
            obs.reset_tracing()

        pairs = _tree_names(spans)
        verify_events_spans = [p for p in pairs if p[0] == "verify.event"]
        assert verify_events_spans, "no verify.event spans were emitted"
        assert all(parent == "verify" for _, parent in verify_events_spans)

    def test_stage_spans_carry_their_counters(self, tmp_path):
        memory = InMemorySpanExporter()
        obs.setup_tracing(extra_exporters=[memory])
        try:
            brief, _store = run(StateStore(tmp_path / "s.json"))
            spans = memory.get_finished_spans()
        finally:
            obs.reset_tracing()

        by_name = {s.name: s for s in spans}
        root = by_name["signalbrief.run"]
        assert root.attributes["signalbrief.config"] == brief.config_name

        cluster = by_name["cluster"]
        assert cluster.attributes["events_out"] == brief.metrics.events_after_cluster

        novelty = by_name["novelty"]
        assert novelty.attributes["novel"] == brief.metrics.events_new
        assert novelty.attributes["suppressed"] == brief.metrics.events_suppressed

    def test_running_without_tracing_still_works(self, tmp_path):
        # The no-op path, exercised deliberately rather than only by accident
        # in every other test in this file.
        obs.reset_tracing()
        brief, _store = run(StateStore(tmp_path / "s.json"))
        assert brief.run_id

    def test_run_id_is_honored_when_supplied(self, tmp_path):
        brief, _store = run(StateStore(tmp_path / "s.json"),
                            run_id="deadbeefcafe")
        assert brief.run_id == "deadbeefcafe"

    def test_run_id_is_generated_when_absent(self, tmp_path):
        brief, _store = run(StateStore(tmp_path / "s.json"))
        assert len(brief.run_id) == 12

    def test_brief_carries_the_trace_id_of_its_root_span(self, tmp_path):
        memory = InMemorySpanExporter()
        obs.setup_tracing(extra_exporters=[memory])
        try:
            brief, _store = run(StateStore(tmp_path / "s.json"))
            root = next(s for s in memory.get_finished_spans()
                       if s.name == "signalbrief.run")
        finally:
            obs.reset_tracing()

        from opentelemetry.trace import format_trace_id
        assert brief.trace_id == format_trace_id(root.context.trace_id)

    def test_untraced_run_has_no_trace_id(self, tmp_path):
        obs.reset_tracing()
        brief, _store = run(StateStore(tmp_path / "s.json"))
        assert brief.trace_id is None
