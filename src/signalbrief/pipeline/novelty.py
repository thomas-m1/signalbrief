from __future__ import annotations

from datetime import datetime, timedelta

from signalbrief.models import Event
from signalbrief.state import SeenEvent, StateStore
from signalbrief.text import title_similarity


def _fuzzy_match(event: Event, state: StateStore, title_threshold: float,
                 day_window: int) -> SeenEvent | None:
    """The same story under a reworded headline, a different type label, or
    across a bucket boundary.

    Entity must match and the announcement date must be within the window,
    but event_type is deliberately NOT required to match. A follow-up live
    run (2026-07-31) found the model apply inconsistent type labels --
    launch vs funding, funding vs financial -- to the SAME real story across
    separate extraction calls, both genuine boundary cases in the controlled
    vocabulary (is committing capital to an external fund "funding" or a
    "launch"?). A near-identical headline is much stronger evidence of "same
    event" than a category label sitting on that boundary, so headline
    similarity does the separating work here, not event_type.
    """
    for seen in state.seen:
        if seen.entity != event.entity:
            continue
        if event.announcement_date is not None and seen.announcement_date is not None:
            gap = abs((event.announcement_date - seen.announcement_date).days)
            if gap > day_window:
                continue
        if title_similarity(event.headline, seen.headline) >= title_threshold:
            return seen
    return None


def classify_novelty(events: list[Event], state: StateStore, now: datetime,
                     title_threshold: float = 0.35, day_window: int = 7) -> None:
    """Label each event new / updated / already_reported, in place.

    Exact key match first, then a fuzzy fallback. A fuzzy match on a DIFFERENT
    key means the story developed rather than repeated, which is `updated` --
    that distinction is why Brief carries new_events and updated_events
    separately.

    title_threshold=0.35, not cluster_events' 0.5: measured on a live
    double-run (configs/ecosystem.yaml, 2026-07-31), two genuinely repeated
    stories -- independently reworded by different outlets across runs --
    scored 0.385 and 0.357, both below the 0.5 default and both misclassified
    "new". Real cross-outlet rewording of one story diverges further than the
    0.56-scoring canonical test pair the 0.5 default was set from. This
    threshold is intentionally lower than clustering's: clustering's risk is
    merging two distinct same-day stories from one run, novelty's risk is
    failing the tracker's core promise, so the two are tuned independently
    even though they share an algorithm.

    Both new and updated events are recorded. Recording only new ones would
    leave a reworded event matching fuzzily forever instead of settling.
    """
    for event in events:
        exact = state.get(event.key)
        if exact is not None:
            event.status = "already_reported"
            event.first_seen = exact.first_seen
            continue

        similar = _fuzzy_match(event, state, title_threshold, day_window)
        if similar is not None:
            event.status = "updated"
            event.first_seen = similar.first_seen
        else:
            event.status = "new"
            event.first_seen = now

        state.record(event, event.first_seen or now)
