from __future__ import annotations

from datetime import date

from signalbrief.models import Degradation, Evidence
from signalbrief.pipeline.evidence import EvidenceStore
from signalbrief.tavily import SearchClient
from signalbrief.text import canonicalize_url

_RECENCY_HALF_LIFE_DAYS = 7.0


def _recency_weight(published: date | None, today: date) -> float:
    if published is None:
        return 0.5
    age = max((today - published).days, 0)
    return 0.5 ** (age / _RECENCY_HALF_LIFE_DAYS)


def rank_for_extraction(store: EvidenceStore, top_k: int,
                        today: date) -> list[Evidence]:
    """Rank by Tavily relevance score weighted by recency."""
    ranked = sorted(
        store.items,
        key=lambda e: e.source.score * _recency_weight(e.source.published_date, today),
        reverse=True,
    )
    return ranked[:top_k]


def extract_content(store: EvidenceStore, client: SearchClient, top_k: int,
                    today: date) -> list[Degradation]:
    """Fetch full text for the top-ranked evidence. Failures degrade the run."""
    selected = rank_for_extraction(store, top_k, today)
    if not selected:
        return []

    # Keyed on the canonical form because Tavily may return a followed or
    # normalized URL. An exact-string join silently dropped that content and
    # then blamed the source with a "no content returned" degradation.
    by_url = {canonicalize_url(e.source.url): e.id for e in selected}
    request_urls = [e.source.url for e in selected]

    try:
        response = client.extract(request_urls)
    except Exception as exc:  # noqa: BLE001 - degrade and report
        return [Degradation(stage="extract", subject="batch", reason=str(exc))]

    degraded: list[Degradation] = []
    returned: set[str] = set()
    for item in response.get("results", []):
        url = canonicalize_url(item.get("url", ""))
        text = item.get("raw_content") or item.get("content") or ""
        evidence_id = by_url.get(url)
        if evidence_id and text:
            store.set_text(evidence_id, text)
            returned.add(url)

    for evidence in selected:
        if canonicalize_url(evidence.source.url) not in returned:
            degraded.append(Degradation(stage="extract",
                                        subject=evidence.source.url,
                                        reason="no content returned"))
    return degraded
