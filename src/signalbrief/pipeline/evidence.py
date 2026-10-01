from __future__ import annotations

from datetime import datetime

from signalbrief.models import Evidence, Source
from signalbrief.text import canonicalize_url, jaccard, shingles


def dedup_sources(sources: list[Source], threshold: float = 0.8) -> list[Source]:
    """Collapse duplicates by canonical URL, then by near-duplicate title.

    The same story is routinely syndicated across dozens of outlets, so URL
    dedup alone is not enough.
    """
    by_url: dict[str, Source] = {}
    for source in sources:
        key = canonicalize_url(source.url)
        existing = by_url.get(key)
        if existing is None or source.score > existing.score:
            by_url[key] = source

    kept: list[Source] = []
    fingerprints: list[set[str]] = []
    for source in sorted(by_url.values(), key=lambda item: item.score, reverse=True):
        # Title only, NOT title+url: syndicated reprints differ precisely in
        # their URL, so including it drives the score below threshold and
        # defeats the check (measured 0.54 vs 1.00 on an identical headline).
        fingerprint = shingles(source.title, n=3)
        if any(jaccard(fingerprint, seen) >= threshold for seen in fingerprints):
            continue
        kept.append(source)
        fingerprints.append(fingerprint)
    return kept


class EvidenceStore:
    """Holds retrieved content outside model context for the whole run.

    Nothing here is ever passed to a model wholesale. Stage 5 pulls one item
    at a time, which is what keeps prompt size independent of corpus size.
    """

    def __init__(self, now: datetime) -> None:
        self._now = now
        self._items: dict[str, Evidence] = {}
        self._counter = 0

    @property
    def items(self) -> list[Evidence]:
        return list(self._items.values())

    def add_sources(self, sources: list[Source]) -> None:
        for source in sources:
            self._counter += 1
            evidence_id = f"E{self._counter}"
            self._items[evidence_id] = Evidence(
                id=evidence_id, source=source, retrieved_at=self._now,
                snippet=source.snippet,
            )

    def get(self, evidence_id: str) -> Evidence | None:
        return self._items.get(evidence_id)

    def set_text(self, evidence_id: str, text: str) -> None:
        if evidence_id in self._items:
            self._items[evidence_id].text = text
