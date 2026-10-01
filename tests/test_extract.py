from datetime import date, datetime, timezone

from signalbrief.models import Source
from signalbrief.pipeline.evidence import EvidenceStore
from signalbrief.pipeline.extract import extract_content, rank_for_extraction
from signalbrief.tavily import FixtureTavilyClient


def store_with(sources):
    store = EvidenceStore(now=datetime.now(timezone.utc))
    store.add_sources(sources)
    return store


class TestRanking:
    def test_prefers_high_score(self):
        store = store_with([
            Source(url="https://a.com/1", title="A", score=0.2),
            Source(url="https://b.com/2", title="B", score=0.9),
        ])
        ranked = rank_for_extraction(store, top_k=1, today=date(2026, 8, 6))
        assert ranked[0].source.url == "https://b.com/2"

    def test_prefers_recent_when_scores_tie(self):
        store = store_with([
            Source(url="https://a.com/1", title="A", score=0.5,
                   published_date=date(2026, 1, 1)),
            Source(url="https://b.com/2", title="B", score=0.5,
                   published_date=date(2026, 8, 5)),
        ])
        ranked = rank_for_extraction(store, top_k=1, today=date(2026, 8, 6))
        assert ranked[0].source.url == "https://b.com/2"

    def test_missing_published_date_does_not_crash_ranking(self):
        store = store_with([Source(url="https://a.com/1", title="A", score=0.5)])
        ranked = rank_for_extraction(store, top_k=1, today=date(2026, 8, 6))
        assert len(ranked) == 1

    def test_top_k_limits_selection(self):
        store = store_with([Source(url=f"https://a.com/{i}", title="A", score=i / 10)
                            for i in range(5)])
        assert len(rank_for_extraction(store, top_k=2, today=date(2026, 8, 6))) == 2


class TestExtractContent:
    def test_populates_text(self):
        store = store_with([Source(url="https://a.com/1", title="A", score=0.9)])
        client = FixtureTavilyClient(
            {"extract_responses": {"https://a.com/1": {"raw_content": "body text"}}}
        )
        degraded = extract_content(store, client, top_k=1, today=date(2026, 8, 6))
        assert store.get("E1").text == "body text"
        assert degraded == []

    def test_miss_degrades_rather_than_raising(self):
        store = store_with([Source(url="https://a.com/1", title="A", score=0.9)])
        degraded = extract_content(store, FixtureTavilyClient({}), top_k=1,
                                   today=date(2026, 8, 6))
        assert degraded and degraded[0].stage == "extract"

    def test_client_exception_degrades_the_whole_batch(self):
        class BrokenClient:
            def search(self, query, **kwargs):
                return {"results": []}

            def extract(self, urls):
                raise RuntimeError("connection reset")

        store = store_with([Source(url="https://a.com/1", title="A", score=0.9)])
        degraded = extract_content(store, BrokenClient(), top_k=1,
                                   today=date(2026, 8, 6))
        assert degraded and "connection reset" in degraded[0].reason

    def test_empty_store_returns_no_degradations(self):
        store = store_with([])
        assert extract_content(store, FixtureTavilyClient({}), top_k=5,
                               today=date(2026, 8, 6)) == []

    def test_prefers_raw_content_over_content_field(self):
        store = store_with([Source(url="https://a.com/1", title="A", score=0.9)])
        client = FixtureTavilyClient({"extract_responses": {
            "https://a.com/1": {"raw_content": "full", "content": "snippet"}
        }})
        extract_content(store, client, top_k=1, today=date(2026, 8, 6))
        assert store.get("E1").text == "full"

    def test_extract_matches_a_redirected_url(self):
        # Tavily may return the followed/normalized URL, not the one we
        # asked for. Joining on the exact string dropped that content AND
        # emitted a "no content returned" degradation blaming the source.
        store = store_with([
            Source(url="https://a.com/post?utm_source=x", title="T", score=0.9)
        ])

        class Client:
            def search(self, query, **kwargs):
                return {"results": []}

            def extract(self, urls):
                return {"results": [{"url": "https://a.com/post",
                                     "raw_content": "full text"}]}

        degraded = extract_content(store, Client(), top_k=5,
                                   today=date(2026, 7, 31))

        assert store.items[0].text == "full text"
        assert degraded == []

    def test_degradation_reports_the_original_url_not_the_canonical_one(self):
        # The brief shows this to a human; a stripped URL is worse to debug.
        store = store_with([
            Source(url="https://a.com/post?utm_source=x", title="T", score=0.9)
        ])
        degraded = extract_content(store, FixtureTavilyClient({}), top_k=5,
                                   today=date(2026, 7, 31))
        assert degraded[0].subject == "https://a.com/post?utm_source=x"
