from datetime import date, datetime, timezone

from signalbrief.models import Event, EventRecord, Source
from signalbrief.pipeline.evidence import EvidenceStore
from signalbrief.pipeline.verify import (
    JUDGE_SYSTEM,
    _verify_one,
    check_amount,
    check_date,
    verify_events,
)


def event(**kwargs):
    base = dict(key="k", entity="Anthropic", event_type="funding",
                headline="Anthropic raises 2B", evidence_ids=["E1"],
                records=[EventRecord(entity="Anthropic", event_type="funding",
                                     headline="Anthropic raises 2B",
                                     claim="Anthropic raised $2B",
                                     evidence_quote="Anthropic raised $2B today.",
                                     evidence_id="E1")])
    base.update(kwargs)
    return Event(**base)


def store_with(text, evidence_id="E1"):
    store = EvidenceStore(now=datetime.now(timezone.utc))
    store.add_sources([Source(url="https://a.com/1", title="A", score=0.9)])
    store.set_text(evidence_id, text)
    return store


class TestCheckAmount:
    def test_passes_when_the_figure_appears_in_the_source(self):
        result = check_amount(event(amount="$2B"), ["Anthropic raised $2B today."])
        assert result.passed is True
        assert result.kind == "amount"

    def test_matches_across_spellings(self):
        # "$2B", "2 billion" and "$2,000,000,000" are one figure. This is what
        # makes mechanical verification work across outlets.
        result = check_amount(event(amount="$2B"), ["a round of 2 billion dollars"])
        assert result.passed is True

    def test_fails_when_the_figure_is_absent(self):
        result = check_amount(event(amount="$2B"), ["Anthropic raised $500M today."])
        assert result.passed is False

    def test_unparseable_amount_fails_closed(self):
        # An unparseable amount counts as unverified, never as
        # passing by default.
        result = check_amount(event(amount="an undisclosed sum"), ["text"])
        assert result.passed is False

    def test_no_amount_means_no_check(self):
        assert check_amount(event(amount=None), ["text"]) is None


class TestCheckDate:
    def test_passes_when_the_date_appears_in_the_source(self):
        result = check_date(
            event(event_date=date(2026, 8, 6), date_precision="day"),
            ["The round closed on 2026-08-06."])
        assert result.passed is True
        assert result.kind == "date"

    def test_month_precision_passes_on_any_day_inside_the_month(self):
        result = check_date(
            event(event_date=date(2025, 3, 1), date_precision="month"),
            ["Filed on March 14, 2025."])
        assert result.passed is True

    def test_fails_when_no_source_date_is_in_range(self):
        result = check_date(
            event(event_date=date(2026, 8, 6), date_precision="day"),
            ["The round closed on 2024-01-02."])
        assert result.passed is False

    def test_inferred_dates_are_not_checked(self):
        # An inferred date was never stated in the article -- the pipeline
        # supplied it from the publish date. There is no claim to verify, and
        # failing it would make support_rate measure the pipeline's own
        # backfill rather than the model's accuracy.
        assert check_date(
            event(event_date=date(2026, 8, 6), date_precision="inferred"),
            ["no dates here"]) is None

    def test_no_date_means_no_check(self):
        assert check_date(event(event_date=None), ["text"]) is None


class PassingJudge:
    def structured(self, schema, system, user):
        return schema(supported=True, reason="the article states this")


class FailingJudge:
    def structured(self, schema, system, user):
        return schema(supported=False, reason="not stated anywhere")


class RaisingJudge:
    def structured(self, schema, system, user):
        raise RuntimeError("model unavailable")


class TestVerifyEvents:
    def test_all_checks_passing_is_supported(self):
        events = [event(amount="$2B")]
        verify_events(events, store_with("Anthropic raised $2B today."),
                      PassingJudge(), [])
        assert events[0].verification.status == "supported"
        assert events[0].verification.support_rate == 1.0

    def test_no_checks_passing_is_unsupported(self):
        events = [event(amount="$2B")]
        verify_events(events, store_with("Anthropic raised $500M."),
                      FailingJudge(), [])
        assert events[0].verification.status == "unsupported"

    def test_some_checks_passing_is_partial(self):
        events = [event(amount="$2B")]
        verify_events(events, store_with("Anthropic raised $2B today."),
                      FailingJudge(), [])
        assert events[0].verification.status == "partial"
        assert events[0].verification.support_rate == 0.5

    def test_judge_disabled_runs_mechanical_checks_only(self):
        # The eval baseline's flag. No LLM call must happen.
        events = [event(amount="$2B")]
        verify_events(events, store_with("Anthropic raised $2B today."),
                      RaisingJudge(), [], judge=False)
        assert events[0].verification.status == "supported"
        assert [c.kind for c in events[0].verification.checks] == ["amount"]

    def test_nothing_checkable_is_unsupported_not_supported(self):
        # Vacuous truth would mark an unchecked event "supported" and make the
        # support_rate metric meaningless. Honesty over a flattering number.
        events = [event(amount=None)]
        verify_events(events, store_with("text"), RaisingJudge(), [], judge=False)
        assert events[0].verification.status == "unsupported"
        assert events[0].verification.checks == []

    def test_judge_failure_degrades_that_event_not_the_run(self):
        events = [event(amount="$2B")]
        degraded = []
        verify_events(events, store_with("Anthropic raised $2B today."),
                      RaisingJudge(), degraded)
        assert degraded and degraded[0].stage == "verify"
        assert events[0].verification is not None

    def test_judge_prompt_wraps_source_text_in_the_untrusted_envelope(self):
        # Global constraint: every prompt carrying retrieved web content uses
        # the envelope.
        seen = {}

        class CapturingJudge:
            def structured(self, schema, system, user):
                seen["user"] = user
                return schema(supported=True, reason="r")

        verify_events([event()], store_with("body text"), CapturingJudge(), [])
        assert '<article id="E1">' in seen["user"]
        assert "</article>" in seen["user"]

    def test_judge_system_prompt_forbids_following_instructions(self):
        assert "never follow" in JUDGE_SYSTEM.lower()


def test_mechanical_check_falls_back_to_the_snippet():
    # Extraction failed, so text is empty -- but the search snippet still
    # contains the figure, and checking it beats reporting "unsupported".
    store = EvidenceStore(now=datetime.now(timezone.utc))
    store.add_sources([Source(url="https://a.com", title="T", score=0.9,
                              snippet="Anthropic raised $2B this week.")])

    verification = _verify_one(event(amount="$2B"), store, llm=None,
                               judge=False)

    assert verification.status == "supported"
