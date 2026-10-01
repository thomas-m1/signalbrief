from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed

from signalbrief import obs
from signalbrief.config import Config
from signalbrief.models import Degradation, Source
from signalbrief.tavily import SearchClient
from signalbrief.text import domain_of, normalize_date

# Searches are independent and I/O-bound; a watchlist of six entities issues
# 18 of them.
DEFAULT_MAX_CONCURRENCY = 5


def retrieve(queries: list[str], config: Config, client: SearchClient,
             max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
             ) -> tuple[list[Source], list[Degradation]]:
    """Search every query concurrently.

    A failing query degrades the run, it does not end it. Results are
    reassembled in query order, not completion order, so concurrency does not
    make retrieval nondeterministic.
    """
    if not queries:
        return [], []

    params: dict = {
        "topic": "news",            # required for published_date and days
        "time_range": config.window,
        "max_results": config.max_results_per_query,
    }
    if config.include_domains:
        params["include_domains"] = config.include_domains
    if config.exclude_domains:
        params["exclude_domains"] = config.exclude_domains

    responses: dict[str, dict] = {}
    failures: dict[str, str] = {}

    workers = max(1, min(max_concurrency, len(queries)))
    # The worker itself opens no span, but client.search does (tavily.py).
    # Without this the search spans become orphan roots.
    search = obs.in_current_context(client.search)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(search, q, **params): q for q in queries}
        for future in as_completed(futures):
            query = futures[future]
            try:
                responses[query] = future.result()
            except Exception as exc:  # noqa: BLE001 - degrade and report
                failures[query] = str(exc)

    sources: list[Source] = []
    degraded: list[Degradation] = []

    for query in queries:
        if query in failures:
            degraded.append(Degradation(stage="retrieve", subject=query,
                                        reason=failures[query]))
            continue

        results = responses.get(query, {}).get("results", [])
        if not results:
            degraded.append(Degradation(stage="retrieve", subject=query,
                                        reason="no results"))
            continue

        for item in results:
            url = item.get("url", "")
            published = item.get("published_date")
            sources.append(Source(
                url=url,
                title=item.get("title", "Untitled"),
                score=float(item.get("score", 0.0)),
                published_date=normalize_date(published) if published else None,
                domain=domain_of(url),
                snippet=item.get("content", "") or "",
            ))

    return sources, degraded
