from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field

# How precisely an event's date is known.
#   day / month / year -- as stated by the article
#   inferred           -- not stated; the article's publish date was used
DatePrecision = Literal["day", "month", "year", "inferred"]

# A controlled vocabulary, because clustering matches event_type by equality:
# free text produced "launch", "product launch", and "stock_decline" for what
# should have been two types, and those would never have clustered.
EventType = Literal[
    "funding", "launch", "leadership", "acquisition",
    "partnership", "legal", "financial", "other",
]

# Where the event sits relative to actually having happened.
#   completed -- it happened
#   planned   -- scheduled or intended for the future
#   cancelled -- was going to happen, now called off (still newsworthy)
#   rumored   -- reported as in talks or unconfirmed
# Deliberately excludes "announced": everything in a news article has been
# announced, so it cannot discriminate between events.
EventStatus = Literal["completed", "planned", "cancelled", "rumored"]


class Source(BaseModel):
    """A single Tavily search result, before any content is extracted."""

    url: str
    title: str
    score: float
    published_date: date | None = None
    domain: str = ""
    snippet: str = ""


class Evidence(BaseModel):
    """A Source plus its extracted full text, keyed for citation ("E1", "E2", …)."""

    id: str
    source: Source
    text: str = ""
    snippet: str = ""
    retrieved_at: datetime


class EventRecord(BaseModel):
    """One article's claim about one event, before clustering across outlets.

    Two dates, deliberately separate:
      announcement_date -- when this became public. Drives recency filtering
                           and novelty, because the question a tracker answers
                           is "did this become news this week", not "did the
                           underlying event happen recently".
      event_date        -- when the thing occurs or occurred. May be in the
                           future ("will launch in 2027") and is preserved
                           rather than clamped.

    Both are distinct from `Source.published_date` (when the article ran) and
    `Evidence.retrieved_at` (when we fetched it). Conflating them is what let a
    recap article's 2023 background surface as this week's news.
    """

    entity: str
    event_type: EventType = "other"
    headline: str
    announcement_date: date | None = None
    announcement_precision: DatePrecision | None = None
    event_date: date | None = None
    date_precision: DatePrecision | None = None
    event_status: EventStatus = "completed"
    amount: str | None = None
    claim: str
    evidence_quote: str = ""
    evidence_id: str
    materiality: float = 0.0
    is_background: bool = False


class CheckResult(BaseModel):
    """One mechanical or judged check performed against an event's claim."""

    kind: str  # "amount" | "date" | "prose"
    target: str
    passed: bool
    detail: str = ""


class Verification(BaseModel):
    """The aggregate verification outcome for one Event."""

    status: str  # "supported" | "partial" | "unsupported"
    checks: list[CheckResult] = Field(default_factory=list)
    support_rate: float = 0.0


class Event(BaseModel):
    """A cluster of EventRecords describing the same real-world event.

    Carries the date and status fields its records do, because novelty keys on
    announcement_date and rendering shows event_status. How each field is
    derived from its records is in pipeline.cluster._build_event.

    is_background is deliberately absent: filter_by_recency drops background
    records before clustering, so an Event cannot contain one.
    """

    key: str
    entity: str
    event_type: EventType = "other"
    headline: str
    announcement_date: date | None = None
    announcement_precision: DatePrecision | None = None
    event_date: date | None = None
    date_precision: DatePrecision | None = None
    event_status: EventStatus = "completed"
    amount: str | None = None
    records: list[EventRecord] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    materiality: float = 0.0
    verification: Verification | None = None
    first_seen: datetime | None = None
    status: str = "new"  # "new" | "updated" | "already_reported"


class RecencyStats(BaseModel):
    """What the recency filter dropped, and why.

    Counted rather than silently discarded so the eval harness can measure
    whether the filter is too aggressive.
    """

    background: int = 0
    out_of_window: int = 0


class Degradation(BaseModel):
    """A recoverable failure in one unit of work; the run continues without it."""

    stage: str
    subject: str
    reason: str


class RunMetrics(BaseModel):
    """Aggregate counters for one pipeline run, rendered in the brief footer."""

    articles_retrieved: int = 0
    articles_after_dedup: int = 0
    articles_extracted: int = 0
    articles_truncated: int = 0
    events_before_cluster: int = 0
    events_background: int = 0
    events_out_of_window: int = 0
    events_after_cluster: int = 0
    events_below_floor: int = 0
    events_new: int = 0
    events_suppressed: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    support_rate: float = 0.0


class Brief(BaseModel):
    """The output of one run_once() call."""

    config_name: str
    run_id: str
    trace_id: str | None = None
    window: str
    generated_at: datetime
    new_events: list[Event] = Field(default_factory=list)
    updated_events: list[Event] = Field(default_factory=list)
    suppressed_count: int = 0
    metrics: RunMetrics
    degraded: list[Degradation] = Field(default_factory=list)
