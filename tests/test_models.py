from datetime import date, datetime, timezone

import pytest
from pydantic import ValidationError

from signalbrief.models import (
    Brief, Degradation, Event, EventRecord, Evidence, RunMetrics, Source,
    Verification,
)

NOW = datetime.now(timezone.utc)


def test_source_roundtrip():
    s = Source(url="https://ex.com/a", title="T", score=0.9,
               published_date=date(2026, 8, 6), domain="ex.com")
    assert Source.model_validate(s.model_dump()) == s


def test_evidence_text_is_empty_until_extraction():
    e = Evidence(id="E1", source=Source(url="u", title="t", score=0.1),
                 retrieved_at=NOW)
    assert e.text == ""


def test_event_defaults_to_new_and_unverified():
    ev = Event(key="k", entity="OpenAI", event_type="funding", headline="h")
    assert ev.status == "new"
    assert ev.verification is None


def test_event_record_materiality_defaults_to_zero():
    r = EventRecord(entity="OpenAI", event_type="funding", headline="h",
                    claim="c", evidence_id="E1")
    assert r.materiality == 0.0


def test_list_fields_are_not_shared_between_instances():
    # A mutable default would make every Event share one list.
    a = Event(key="a", entity="X", event_type="funding", headline="h")
    b = Event(key="b", entity="X", event_type="funding", headline="h")
    a.evidence_ids.append("E1")
    assert b.evidence_ids == []


def test_brief_serializes_to_json():
    b = Brief(config_name="ecosystem", run_id="r1", window="week",
              generated_at=NOW, metrics=RunMetrics())
    assert "ecosystem" in b.model_dump_json()


def test_brief_carries_degradations():
    b = Brief(config_name="c", run_id="r", window="week", generated_at=NOW,
              metrics=RunMetrics(),
              degraded=[Degradation(stage="extract", subject="u", reason="timeout")])
    assert b.degraded[0].reason == "timeout"


def test_brief_trace_id_defaults_to_none():
    # Optional because run_once is callable with tracing switched off, and a
    # brief from an untraced run must not carry a fabricated id.
    b = Brief(config_name="c", run_id="r", window="week", generated_at=NOW,
              metrics=RunMetrics())
    assert b.trace_id is None


def test_verification_roundtrip():
    v = Verification(status="partial", support_rate=0.5)
    assert Verification.model_validate(v.model_dump()) == v


def test_run_metrics_tracks_truncated_articles():
    m = RunMetrics()
    assert m.articles_truncated == 0


def test_run_metrics_tracks_recency_drops():
    m = RunMetrics()
    assert m.events_background == 0
    assert m.events_out_of_window == 0


def test_run_metrics_tracks_materiality_drops():
    # Counted, not silently discarded -- the same reason RecencyStats counts
    # its two drop reasons. A floor that is quietly eating half the brief is
    # something the eval must be able to see.
    m = RunMetrics()
    assert m.events_below_floor == 0


class TestEventRecordDateModel:
    # A live run found the pipeline conflated three distinct dates. published_date
    # (when the article ran) and retrieved_at (when we fetched it) already
    # existed; event_date (when the thing actually happened) was frequently
    # None because the model will not invent a day for "March 2025".

    def test_date_precision_defaults_to_none(self):
        r = EventRecord(entity="X", event_type="funding", headline="h",
                        claim="c", evidence_id="E1")
        assert r.date_precision is None

    def test_evidence_quote_defaults_empty(self):
        r = EventRecord(entity="X", event_type="funding", headline="h",
                        claim="c", evidence_id="E1")
        assert r.evidence_quote == ""

    def test_is_background_defaults_false(self):
        r = EventRecord(entity="X", event_type="funding", headline="h",
                        claim="c", evidence_id="E1")
        assert r.is_background is False

    def test_accepts_month_precision(self):
        r = EventRecord(entity="X", event_type="funding", headline="h",
                        claim="c", evidence_id="E1",
                        event_date=date(2025, 3, 1), date_precision="month")
        assert r.date_precision == "month"

    def test_accepts_inferred_precision(self):
        # Set by the pipeline, not the model: undated non-background events
        # fall back to the article's publish date.
        r = EventRecord(entity="X", event_type="funding", headline="h",
                        claim="c", evidence_id="E1",
                        event_date=date(2026, 7, 28), date_precision="inferred")
        assert r.date_precision == "inferred"


def test_event_record_carries_announcement_precision():
    r = EventRecord(entity="X", event_type="funding", headline="h",
                    claim="c", evidence_id="E1")
    assert r.announcement_precision is None


def test_event_carries_the_fields_novelty_keys_on():
    # Novelty keys on announcement_date. An Event with no
    # announcement_date cannot be keyed, and event_status is what makes a
    # "planned" 2027 launch legible in the rendered brief.
    ev = Event(key="k", entity="OpenAI", event_type="funding", headline="h")
    assert ev.announcement_date is None
    assert ev.announcement_precision is None
    assert ev.date_precision is None
    assert ev.event_status == "completed"


def test_event_type_is_constrained_on_event_not_only_on_record():
    # Clustering matches event_type by equality. Free text on Event would
    # reintroduce exactly the "launch" vs "product launch" split the record's
    # controlled vocabulary exists to prevent.
    with pytest.raises(ValidationError):
        Event(key="k", entity="X", event_type="product launch", headline="h")
