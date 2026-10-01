from __future__ import annotations

from datetime import date, timedelta

from signalbrief.text import canonicalize_url, normalize_date


class FixtureMiss(RuntimeError):
    """A replayed run asked for something the fixture does not hold.

    Raised rather than tolerated: a miss silently depresses recall and looks
    like a model failure, which is the most expensive kind of wrong number in
    this harness.
    """


def _published(item: dict) -> date | None:
    raw = item.get("published_date")
    return normalize_date(raw) if raw else None


def filter_to_extractable(capture: dict) -> dict:
    """Drop search results that have no extracted text.

    rank_for_extraction scores by relevance x recency against `today`, so run1 --
    a smaller source set ranked against an earlier date -- can select an article
    the capture never extracted. Restricting both halves to the extracted set
    makes the zero-miss invariant hold by construction, and makes the eval corpus
    exactly the corpus that gets labeled.
    """
    available = {canonicalize_url(url) for url in capture.get("extract_responses", {})}
    search: dict[str, dict] = {}
    dropped = 0

    for query, response in capture.get("search_responses", {}).items():
        results = response.get("results", [])
        kept = [item for item in results
                if canonicalize_url(item.get("url", "")) in available]
        dropped += len(results) - len(kept)
        search[query] = {**response, "results": kept}

    return {
        "planned_queries": list(capture.get("planned_queries", [])),
        "search_responses": search,
        "extract_responses": dict(capture.get("extract_responses", {})),
        "meta": {**capture.get("meta", {}), "unextracted_dropped": dropped},
    }


def split_by_publish_date(capture: dict, cutoff: date) -> tuple[dict, dict]:
    """Derive (run1, run2) from one capture by article publish date.

    run1 is the world as of `cutoff`; run2 is the full capture. A result with no
    publish date goes to run2 only -- we cannot claim it existed before the
    cutoff, and guessing would put a fabricated "already seen" event in front of
    the novelty metric.
    """
    run2 = filter_to_extractable(capture)

    search: dict[str, dict] = {}
    kept_urls: set[str] = set()
    undated: set[str] = set()

    for query, response in run2["search_responses"].items():
        kept = []
        for item in response.get("results", []):
            canonical = canonicalize_url(item.get("url", ""))
            published = _published(item)
            if published is None:
                undated.add(canonical)
                continue
            if published <= cutoff:
                kept.append(item)
                kept_urls.add(canonical)
        search[query] = {**response, "results": kept}

    run1 = {
        "planned_queries": list(run2["planned_queries"]),
        "search_responses": search,
        "extract_responses": {
            url: payload for url, payload in run2["extract_responses"].items()
            if canonicalize_url(url) in kept_urls
        },
        "meta": {**run2["meta"], "arm": "run1",
                 "split_date": cutoff.isoformat(),
                 "undated_excluded": len(undated)},
    }
    run2 = {**run2, "meta": {**run2["meta"], "arm": "run2",
                             "split_date": cutoff.isoformat()}}
    return run1, run2


def publish_histogram(capture: dict) -> dict[date, int]:
    """Distinct articles per publish date.

    Keyed on the canonical URL because one article surfaces under several
    queries; counting occurrences would overstate a day and push the proposed
    split to the wrong date.
    """
    seen: dict[str, date] = {}
    for response in capture.get("search_responses", {}).values():
        for item in response.get("results", []):
            published = _published(item)
            if published is None:
                continue
            canonical = canonicalize_url(item.get("url", ""))
            if canonical not in seen or published < seen[canonical]:
                seen[canonical] = published

    histogram: dict[date, int] = {}
    for published in seen.values():
        histogram[published] = histogram.get(published, 0) + 1
    return histogram


def propose_split_date(histogram: dict[date, int], captured_at: date,
                       window_days: int = 7, fresh_share: float = 0.25) -> date:
    """Suggest a cutoff with news on both sides of it.

    Two constraints pull in opposite directions. The split must sit INSIDE the
    recency window -- a split of `window_days` or more means run2's recency
    filter drops run1's announcements before novelty ever sees them, and the
    suppression metric reports a perfect zero for a completely wrong reason. It
    must also leave enough articles after it that novelty recall has a real
    denominator rather than a fraction over two.

    Returns the LATEST candidate satisfying both, so the overlap set stays as
    large as possible. Falls back to three days when nothing qualifies; the
    caller prints the histogram either way and the author decides.

    The fresh-share check is strict (`>`, not `>=`): a candidate landing
    exactly on the threshold is a coincidence of the data, not a margin, and
    the whole point of a minimum share is to guarantee the novelty-recall
    denominator is more than a token count.
    """
    total = sum(histogram.values())
    for offset in range(2, window_days):
        candidate = captured_at - timedelta(days=offset)
        fresh = sum(count for day, count in histogram.items() if day > candidate)
        if total and fresh / total > fresh_share:
            return candidate
    return captured_at - timedelta(days=3)


def assert_no_misses(client, label: str) -> None:
    """Fail loudly when a replay asked for something the fixture lacks."""
    misses = list(getattr(client, "misses", []))
    if misses:
        raise FixtureMiss(
            f"{label}: {len(misses)} fixture miss(es); first 5: {misses[:5]}"
        )
