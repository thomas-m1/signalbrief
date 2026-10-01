from __future__ import annotations

import hashlib
import re
from datetime import date, timedelta

from signalbrief.models import Event, EventRecord
from signalbrief.pipeline.events import _latest_possible_date
from signalbrief.text import title_similarity

# Finest first. `inferred` ranks below every stated precision because it was
# never in the article -- the pipeline supplied it from the publish date.
_PRECISION_ORDER = {"day": 3, "month": 2, "year": 1, "inferred": 0}


def _precision_rank(precision: str | None) -> int:
    return _PRECISION_ORDER.get(precision or "", -1)


def _possible_range(anchor: date, precision: str | None) -> tuple[date, date]:
    return anchor, _latest_possible_date(anchor, precision)


def _dates_compatible(a: date | None, a_precision: str | None,
                      b: date | None, b_precision: str | None,
                      tolerance_days: int = 3) -> bool:
    """Could these two dates refer to the same event?

    Compares the full range each date could mean given its precision, with a
    few days of slack. The slack matters because most announcement dates are
    `inferred` from the article's publish date, and two outlets covering one
    announcement routinely publish a day or two apart -- an exact-equality
    rule would refuse to cluster the same story.

    A missing date is treated as compatible: it cannot disprove a match, and
    splitting a real cluster is the failure this stage exists to avoid.
    """
    if a is None or b is None:
        return True
    a_start, a_end = _possible_range(a, a_precision)
    b_start, b_end = _possible_range(b, b_precision)
    slack = timedelta(days=tolerance_days)
    return a_start - slack <= b_end and b_start - slack <= a_end


def make_event_key(entity: str, event_type: str,
                   announcement_date: date | None, headline: str) -> str:
    """The stable cross-run identity of an event, used by novelty.

    (entity, type, ISO-week bucket, normalized headline hash). The week bucket
    absorbs a day of drift in the announcement date; novelty's fuzzy fallback
    absorbs the rest, including an event that straddles a week boundary.
    """
    bucket = announcement_date.strftime("%G-W%V") if announcement_date else "undated"
    normalized = " ".join(re.findall(r"[a-z0-9]+", headline.lower()))
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:8]
    return f"{entity}|{event_type}|{bucket}|{digest}"


def _records_linked(a: EventRecord, b: EventRecord,
                    title_threshold: float, tolerance_days: int) -> bool:
    """Symmetric pairwise test: could these two records describe the same event?

    Entity and event_type must match exactly -- both are controlled values
    after the EventType enum and entity snapping to the watchlist, which is
    what makes equality safe here. Dates must be compatible, and the headlines
    must be similar.
    """
    if a.entity != b.entity or a.event_type != b.event_type:
        return False
    if not _dates_compatible(a.announcement_date, a.announcement_precision,
                             b.announcement_date, b.announcement_precision,
                             tolerance_days):
        return False
    return title_similarity(a.headline, b.headline) >= title_threshold


def _build_event(records: list[EventRecord]) -> Event:
    """Collapse a cluster into one Event."""
    dated = [r for r in records if r.announcement_date is not None]
    earliest = min(dated, key=lambda r: r.announcement_date) if dated else records[0]

    # Finest stated precision wins; ties go to the most material record, so a
    # single outlet stating the exact day is not discarded for one that said
    # "March".
    representative = max(
        records,
        key=lambda r: (_precision_rank(r.date_precision), r.materiality),
    )
    lead = max(records, key=lambda r: r.materiality)

    return Event(
        key=make_event_key(lead.entity, lead.event_type,
                           earliest.announcement_date, lead.headline),
        entity=lead.entity,
        event_type=lead.event_type,
        headline=lead.headline,
        announcement_date=earliest.announcement_date,
        announcement_precision=earliest.announcement_precision,
        event_date=representative.event_date,
        date_precision=representative.date_precision,
        event_status=representative.event_status,
        amount=next((r.amount for r in records if r.amount), None),
        records=list(records),
        evidence_ids=[r.evidence_id for r in records],
        materiality=max(r.materiality for r in records),
    )


def cluster_events(records: list[EventRecord], title_threshold: float = 0.5,
                   tolerance_days: int = 3) -> list[Event]:
    """Group per-article records into the real-world events they describe.

    Connected-components over pairwise matches (union-find), not greedy
    incremental clustering. A single-pass greedy algorithm joins each record
    to the FIRST existing cluster it matches and never revisits that
    decision -- so a "bridge" article, similar enough to two otherwise
    dissimilar headlines to link them, only pulls one of the two clusters
    in, permanently splitting one real event into two. Connected-components
    merges transitively through any such bridge, by construction, regardless
    of the order records arrive in. Found live on 2026-07-31: one $15B
    financing story fragmented into three separate state entries from a
    single run.

    Output order is deterministic: clusters are ordered by the position of
    their earliest-appearing member in the input, which matters because
    the eval harness diffs briefs across runs.
    """
    n = len(records)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        root_i, root_j = find(i), find(j)
        if root_i != root_j:
            parent[root_i] = root_j

    for i in range(n):
        for j in range(i + 1, n):
            if _records_linked(records[i], records[j], title_threshold, tolerance_days):
                union(i, j)

    groups: dict[int, list[EventRecord]] = {}
    for i, record in enumerate(records):
        groups.setdefault(find(i), []).append(record)

    # Dict insertion order already follows the input order of each group's
    # first member, since groups are populated by iterating i = 0..n-1.
    return [_build_event(group) for group in groups.values()]


def filter_by_materiality(events: list[Event],
                          floor: float) -> tuple[list[Event], int]:
    """Drop events below the floor. Returns (kept, dropped_count).

    Counted rather than silently discarded, for the same reason RecencyStats
    counts its drops: a floor quietly eating half the brief is something the
    eval has to be able to see.
    """
    kept = [e for e in events if e.materiality >= floor]
    return kept, len(events) - len(kept)
