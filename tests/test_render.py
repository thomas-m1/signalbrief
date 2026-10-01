from datetime import date, datetime, timezone

from signalbrief.models import (
    Brief, CheckResult, Degradation, Event, EventRecord, RunMetrics, Source,
    Verification,
)
from signalbrief.pipeline.evidence import EvidenceStore
from signalbrief.pipeline.render import render_brief

NOW = datetime(2026, 7, 31, 12, 0, tzinfo=timezone.utc)


def store_with_sources():
    store = EvidenceStore(now=NOW)
    store.add_sources([
        Source(url="https://techcrunch.com/a", title="Anthropic raises 2B",
               score=0.9, domain="techcrunch.com"),
        Source(url="https://reuters.com/b", title="Anthropic closes round",
               score=0.8, domain="reuters.com"),
    ])
    return store


def event(**kwargs):
    base = dict(key="k1", entity="Anthropic", event_type="funding",
                headline="Anthropic raises $2B in Series F",
                announcement_date=date(2026, 7, 28), amount="$2B",
                evidence_ids=["E1", "E2"], materiality=0.9,
                records=[EventRecord(entity="Anthropic", event_type="funding",
                                     headline="Anthropic raises $2B",
                                     claim="Anthropic raised $2B",
                                     evidence_quote="Anthropic raised $2B today.",
                                     evidence_id="E1")],
                verification=Verification(status="supported", support_rate=1.0))
    base.update(kwargs)
    return Event(**base)


def brief(**kwargs):
    base = dict(config_name="ecosystem", run_id="r1", window="week",
                generated_at=NOW, metrics=RunMetrics())
    base.update(kwargs)
    return Brief(**base)


class TestRenderBrief:
    def test_includes_config_name_and_window(self):
        out = render_brief(brief(), store_with_sources())
        assert "ecosystem" in out
        assert "week" in out

    def test_renders_new_events_with_their_headlines(self):
        out = render_brief(brief(new_events=[event()]), store_with_sources())
        assert "Anthropic raises $2B in Series F" in out

    def test_every_event_carries_its_citations(self):
        # A claim without a source is the thing this whole pipeline exists to
        # avoid shipping.
        out = render_brief(brief(new_events=[event()]), store_with_sources())
        assert "https://techcrunch.com/a" in out
        assert "https://reuters.com/b" in out

    def test_shows_verification_status(self):
        # Matched with the "verification: " prefix on purpose: a bare
        # "supported" substring is also present inside "unsupported", so the
        # loose assertion would pass even when the status is the opposite.
        out = render_brief(brief(new_events=[event()]), store_with_sources())
        assert "verification: supported" in out.lower()

    def test_unsupported_events_are_flagged_not_hidden(self):
        # Unsupported claims are flagged, never silently shipped.
        unsupported = event(verification=Verification(status="unsupported",
                                                      support_rate=0.0))
        out = render_brief(brief(new_events=[unsupported]), store_with_sources())
        assert "verification: unsupported" in out.lower()

    def test_updated_events_get_their_own_section(self):
        out = render_brief(
            brief(new_events=[], updated_events=[event(status="updated")]),
            store_with_sources())
        assert "updated" in out.lower()

    def test_reports_the_suppressed_count(self):
        out = render_brief(brief(suppressed_count=4), store_with_sources())
        assert "4" in out

    def test_degradations_are_stated_plainly(self):
        # The brief says what was skipped and why.
        out = render_brief(
            brief(degraded=[Degradation(stage="extract", subject="https://x.com/1",
                                        reason="timeout")]),
            store_with_sources())
        assert "timeout" in out
        assert "https://x.com/1" in out

    def test_renders_run_metrics(self):
        metrics = RunMetrics(articles_retrieved=42, input_tokens=1000,
                             output_tokens=500)
        out = render_brief(brief(metrics=metrics), store_with_sources())
        assert "42" in out

    def test_an_empty_brief_still_renders_something_readable(self):
        # A quiet week is a real outcome, not an error. It must not render a
        # blank file that reads like a crash.
        out = render_brief(brief(), store_with_sources())
        assert "No new events" in out

    def test_output_is_markdown(self):
        out = render_brief(brief(new_events=[event()]), store_with_sources())
        assert out.startswith("#")

    def test_trace_id_is_shown_when_present(self):
        # A brief read later from git history should carry the same
        # correlation key the operator saw at run time -- otherwise trace_id
        # only ever existed in that run's ephemeral terminal output.
        out = render_brief(brief(trace_id="b665c5d7bb6608b7a1bd8eefaea6cd20"),
                           store_with_sources())
        assert "b665c5d7bb6608b7a1bd8eefaea6cd20" in out

    def test_trace_id_line_is_omitted_when_absent(self):
        # The common case: no OTLP backend configured, so a trace_id would
        # resolve to nothing anywhere. A "Trace: none" line would be clutter
        # for a field that is dead by default.
        out = render_brief(brief(trace_id=None), store_with_sources())
        assert "Trace" not in out

    def test_shows_announcement_date_and_precision(self):
        # Live run, 2026-07-31: a duplicate story slipped through as "new"
        # because announcement_date -- the field novelty actually keys on --
        # was invisible in the rendered brief, so it couldn't be eyeballed
        # against a prior run. event_date alone does not show this.
        with_announcement = event(announcement_date=date(2026, 7, 28),
                                  announcement_precision="day")
        out = render_brief(brief(new_events=[with_announcement]), store_with_sources())
        assert "2026-07-28" in out
        assert "announced" in out.lower()

    def test_surfaces_individual_check_results_with_their_detail(self):
        # A "partial" status alone doesn't say which check failed or why.
        checked = event(verification=Verification(
            status="partial", support_rate=0.5,
            checks=[
                CheckResult(kind="amount", target="$2B", passed=False,
                           detail="2000000000 not among [500000000] in source"),
                CheckResult(kind="prose", target="h", passed=True,
                           detail="the article states this"),
            ]))
        out = render_brief(brief(new_events=[checked]), store_with_sources())
        assert "2000000000 not among [500000000] in source" in out
        assert "the article states this" in out
