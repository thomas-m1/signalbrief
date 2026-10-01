from datetime import date

from signalbrief.config import Config
from signalbrief.pipeline.retrieve import retrieve
from signalbrief.tavily import FixtureTavilyClient

FIXTURE = {
    "search_responses": {
        "q1": {"results": [
            {"url": "https://ex.com/a", "title": "A", "content": "ca",
             "score": 0.9, "published_date": "2026-08-06"},
            {"url": "https://ex.com/b", "title": "B", "content": "cb", "score": 0.5},
        ]},
    },
}


def test_maps_results_to_sources():
    cfg = Config(name="t", watchlist=["X"])
    sources, degraded = retrieve(["q1"], cfg, FixtureTavilyClient(FIXTURE))
    assert len(sources) == 2
    assert sources[0].url == "https://ex.com/a"
    assert sources[0].published_date == date(2026, 8, 6)
    assert sources[0].domain == "ex.com"
    assert degraded == []


def test_missing_published_date_is_none_not_an_error():
    cfg = Config(name="t", watchlist=["X"])
    sources, _ = retrieve(["q1"], cfg, FixtureTavilyClient(FIXTURE))
    assert sources[1].published_date is None


def test_empty_query_result_degrades_rather_than_raising():
    cfg = Config(name="t", watchlist=["X"])
    sources, degraded = retrieve(["missing"], cfg, FixtureTavilyClient(FIXTURE))
    assert sources == []
    assert degraded and degraded[0].stage == "retrieve"
    assert degraded[0].subject == "missing"


def test_one_bad_query_does_not_lose_the_others():
    cfg = Config(name="t", watchlist=["X"])
    sources, degraded = retrieve(["q1", "missing"], cfg, FixtureTavilyClient(FIXTURE))
    assert len(sources) == 2
    assert len(degraded) == 1


def test_sources_follow_query_order_not_completion_order():
    # Searches run concurrently. Reassembling by completion order
    # would make retrieval nondeterministic and show up as spurious diffs in
    # the eval harness.
    import time

    class SkewedClient:
        """First query is slowest, so completion order reverses query order."""

        def search(self, query, **kwargs):
            time.sleep(0.05 if query == "slow" else 0.0)
            return {"results": [{"url": f"https://ex.com/{query}", "title": query,
                                 "content": "c", "score": 0.5}]}

        def extract(self, urls):
            return {"results": []}

    cfg = Config(name="t", watchlist=["X"])
    sources, _ = retrieve(["slow", "fast1", "fast2"], cfg, SkewedClient())
    assert [s.title for s in sources] == ["slow", "fast1", "fast2"]


def test_empty_query_list_is_handled():
    cfg = Config(name="t", watchlist=["X"])
    assert retrieve([], cfg, FixtureTavilyClient(FIXTURE)) == ([], [])


def test_search_snippet_is_kept():
    # An article whose /extract later fails still has this much to work with.
    cfg = Config(name="t", watchlist=["X"])
    sources, _ = retrieve(["q1"], cfg, FixtureTavilyClient(FIXTURE))
    assert sources[0].snippet == "ca"


def test_passes_domain_filters_through():
    class RecordingClient:
        def __init__(self):
            self.last_kwargs = None

        def search(self, query, **kwargs):
            self.last_kwargs = kwargs
            return {"results": []}

        def extract(self, urls):
            return {"results": []}

    client = RecordingClient()
    cfg = Config(name="t", watchlist=["X"], include_domains=["reuters.com"],
                exclude_domains=["spam.com"])
    retrieve(["q1"], cfg, client)
    assert client.last_kwargs["include_domains"] == ["reuters.com"]
    assert client.last_kwargs["exclude_domains"] == ["spam.com"]
    assert client.last_kwargs["topic"] == "news"
