from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import yaml

from signalbrief.models import EventType
from signalbrief.text import canonicalize_url

_EVENT_TYPES = set(EventType.__args__)

_HEADER = """\
# signalbrief evaluation labels -- {config}
#
# Fill in `events:` for every article: zero, one, or MANY events per article.
#   * Reuse the SAME event_id across articles that describe the SAME real-world
#     event. That mapping is what clustering is scored against.
#   * An article with no material event gets `events: []` -- delete the template
#     block below it. That is a real answer, and the only way spurious
#     extraction can be measured.
#   * url_key is the join key. Do not edit it.
#   * evidence_id is shown for convenience only and is NOT stable across runs.
#
# The system's own extraction is deliberately not shown here. Labels seeded from
# it would inflate every score they are later used to compute.
version: 1
config: {config}
capture: {capture}
split_date: {split_date}
articles:
"""

_ARTICLE = """\
  - url_key: {url_key}
    url: {url}
    evidence_id: {evidence_id}
    title: {title}
    domain: {domain}
    published_date: {published_date}
    text: {text}
    # ---- fill in: zero, one, or many events ----
    # events: []   # <- replace the block below with this if no material event
    events:
      - event_id:            # EV1, EV2 ... reuse across articles for one event
        entity:
        event_type:          # funding|launch|leadership|acquisition|partnership|legal|financial|other
        announcement_date:   # YYYY-MM-DD
        amount:
"""


def _scalar(value: object) -> str:
    """Render a YAML scalar safely.

    json.dumps output is valid YAML for strings and numbers, which sidesteps
    hand-rolled quoting for titles carrying quotes, colons, or newlines.
    """
    if value is None or value == "":
        return "null"
    return json.dumps(value)


def _articles(capture: dict) -> list[dict]:
    """One row per extractable article, deduplicated by canonical URL.

    Search results repeat across queries; the worksheet must not.
    """
    extractable = {canonicalize_url(url) for url in capture.get("extract_responses", {})}
    rows: dict[str, dict] = {}
    for response in capture.get("search_responses", {}).values():
        for item in response.get("results", []):
            key = canonicalize_url(item.get("url", ""))
            if key not in extractable or key in rows:
                continue
            rows[key] = item
    return [{"url_key": key, **item} for key, item in rows.items()]


def slug_for(url_key: str) -> str:
    """Stable, filesystem-safe name for an article's text file."""
    return hashlib.sha256(url_key.encode("utf-8")).hexdigest()[:12]


def write_article_texts(capture: dict, directory: Path) -> dict[str, Path]:
    """Write the text the pipeline actually saw, for the author to read.

    Not the live page: it may have changed since capture, and labeling against
    content the system never received would score the system for someone else's
    edit.
    """
    directory.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for url, payload in capture.get("extract_responses", {}).items():
        key = canonicalize_url(url)
        body = payload.get("raw_content") or payload.get("content") or ""
        path = directory / f"{slug_for(key)}.md"
        path.write_text(f"# {payload.get('title') or key}\n\n<{url}>\n\n{body}")
        written[key] = path
    return written


def build_worksheet(capture: dict, *, config_name: str, capture_path: str,
                    split_date: date | None,
                    text_dir: str = "evals/labels/text") -> str:
    parts = [_HEADER.format(
        config=config_name,
        capture=capture_path,
        split_date=split_date.isoformat() if split_date else "null",
    )]
    for index, article in enumerate(_articles(capture), start=1):
        key = article["url_key"]
        parts.append(_ARTICLE.format(
            url_key=_scalar(key),
            url=_scalar(article.get("url", "")),
            evidence_id=_scalar(f"E{index}"),
            title=_scalar(article.get("title", "")),
            domain=_scalar(article.get("domain", "")),
            published_date=_scalar(article.get("published_date")),
            text=_scalar(f"{text_dir}/{slug_for(key)}.md"),
        ))
    return "".join(parts)


class LabelError(ValueError):
    """The label file cannot be scored against. Reports every problem at once."""


@dataclass(frozen=True)
class Mention:
    """One article's labeled claim about one event."""

    url_key: str
    event_id: str
    entity: str
    event_type: str
    announcement_date: date | None
    amount: str | None


@dataclass(frozen=True)
class GoldEvent:
    """A real-world event, as labeled, spanning one or more articles."""

    event_id: str
    entity: str
    event_type: str
    announcement_date: date | None
    url_keys: frozenset[str]


@dataclass
class LabelSet:
    articles: dict[str, list[Mention]]
    events: dict[str, GoldEvent]
    warnings: list[str] = field(default_factory=list)

    @property
    def mentions(self) -> list[Mention]:
        return [m for mentions in self.articles.values() for m in mentions]


def _as_date(value: object, where: str, errors: list[str]) -> date | None:
    if value in (None, ""):
        return None
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value))
    except ValueError:
        errors.append(f"{where}: cannot parse date {value!r}")
        return None


def load_labels(path: str | Path, capture: dict | None = None) -> LabelSet:
    """Parse, validate, and derive gold events. Raises on any error.

    Every problem is collected before raising. Fixing labels one exception at a
    time, against a file the author is editing by hand, wastes the scarcest
    resource in this phase.

    Passing `capture` additionally checks every url_key against the corpus, so a
    worksheet edited by hand or left over from an earlier capture fails loudly
    instead of scoring its stale articles as events the system missed.
    """
    document = yaml.safe_load(Path(path).read_text()) or {}
    errors: list[str] = []
    warnings: list[str] = []
    articles: dict[str, list[Mention]] = {}
    known = ({canonicalize_url(url) for url in capture.get("extract_responses", {})}
             if capture is not None else None)

    for entry in document.get("articles") or []:
        url_key = entry.get("url_key")
        if not url_key:
            errors.append("an article has no url_key")
            continue
        if url_key in articles:
            errors.append(f"{url_key}: duplicate url_key")
            continue
        if known is not None and url_key not in known:
            errors.append(f"{url_key}: not present in the capture — stale or "
                          f"hand-edited worksheet")
            continue

        raw_events = entry.get("events")
        if raw_events is None:
            errors.append(f"{url_key}: not labeled yet — needs events: [] or an event")
            continue

        mentions: list[Mention] = []
        for raw in raw_events:
            event_id = (raw or {}).get("event_id")
            if event_id in (None, ""):
                errors.append(
                    f"{url_key}: not labeled yet — an event block has no event_id")
                continue
            event_type = raw.get("event_type")
            if event_type not in _EVENT_TYPES:
                errors.append(f"{url_key}/{event_id}: event_type {event_type!r} is not "
                              f"one of {sorted(_EVENT_TYPES)}")
            entity = raw.get("entity")
            if entity in (None, ""):
                errors.append(f"{url_key}/{event_id}: entity is required")
            mentions.append(Mention(
                url_key=url_key,
                event_id=str(event_id),
                entity=str(entity or ""),
                event_type=str(event_type or ""),
                announcement_date=_as_date(raw.get("announcement_date"),
                                           f"{url_key}/{event_id}", errors),
                amount=raw.get("amount") or None,
            ))
        articles[url_key] = mentions

    grouped: dict[str, list[Mention]] = {}
    for mention in (m for ms in articles.values() for m in ms):
        grouped.setdefault(mention.event_id, []).append(mention)

    events: dict[str, GoldEvent] = {}
    for event_id, mentions in grouped.items():
        entities = {m.entity for m in mentions}
        types = {m.event_type for m in mentions}
        if len(entities) > 1:
            errors.append(f"{event_id}: conflicting entity across mentions: "
                          f"{sorted(entities)}")
        if len(types) > 1:
            errors.append(f"{event_id}: conflicting event_type across mentions: "
                          f"{sorted(types)}")
        dates = sorted(m.announcement_date for m in mentions
                       if m.announcement_date is not None)
        if dates and (dates[-1] - dates[0]).days > 3:
            warnings.append(f"{event_id}: announcement dates span "
                            f"{(dates[-1] - dates[0]).days} days — check the labels")
        if len(mentions) == 1:
            warnings.append(f"{event_id}: appears on only one article — intended, or a "
                            f"mistyped id that should have been reused?")
        events[event_id] = GoldEvent(
            event_id=event_id,
            entity=sorted(entities)[0] if entities else "",
            event_type=sorted(types)[0] if types else "",
            # Earliest, matching _build_event's own rule for predicted events.
            announcement_date=dates[0] if dates else None,
            url_keys=frozenset(m.url_key for m in mentions),
        )

    if errors:
        raise LabelError("\n".join(errors))
    return LabelSet(articles=articles, events=events, warnings=warnings)


def seen_in_run1(labels: LabelSet, run1: dict) -> set[str]:
    """Gold events run1 could have reported.

    Derived, not hand-labeled: membership is true by construction of the split,
    so labeling it would restate the experiment's setup.
    """
    present = {canonicalize_url(url) for url in run1.get("extract_responses", {})}
    return {event.event_id for event in labels.events.values()
            if event.url_keys & present}
