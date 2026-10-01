from datetime import datetime, timezone

from signalbrief.models import Source
from signalbrief.pipeline.evidence import EvidenceStore, dedup_sources


def s(url, title="T", score=0.5):
    return Source(url=url, title=title, score=score, domain="ex.com")


class TestDedup:
    def test_exact_url_dedup_after_canonicalization(self):
        out = dedup_sources([s("https://ex.com/a?utm_source=x"), s("https://ex.com/a/")])
        assert len(out) == 1

    def test_dedup_keeps_highest_scoring_duplicate(self):
        out = dedup_sources([s("https://ex.com/a", score=0.4),
                             s("https://ex.com/a", score=0.9)])
        assert len(out) == 1 and out[0].score == 0.9

    def test_near_duplicate_titles_collapse(self):
        # Wire-service reprint: same story, different outlets, identical
        # title. Differing URLs are exactly why the fingerprint is
        # title-only -- including the URL scores this 0.54, below threshold.
        out = dedup_sources([
            s("https://a.com/1", title="Anthropic raises 2B in Series F funding round"),
            s("https://b.com/2", title="Anthropic raises 2B in Series F funding round"),
        ])
        assert len(out) == 1

    def test_reworded_coverage_survives_for_clustering_to_group(self):
        # THE DEDUP/CLUSTERING BOUNDARY. Independently written coverage of one
        # event must NOT be deduped -- stage 6 clustering groups it so a single
        # Event can carry several evidence_ids. Loosening `threshold` until
        # this collapses would gut the eval's clustering metric.
        out = dedup_sources([
            s("https://a.com/1", title="Anthropic raises 2B in Series F funding round"),
            s("https://b.com/2", title="Anthropic closes 2B Series F round"),
        ])
        assert len(out) == 2

    def test_distinct_stories_are_kept(self):
        out = dedup_sources([
            s("https://a.com/1", title="Anthropic raises 2B in Series F funding"),
            s("https://b.com/2", title="OpenAI ships a new reasoning model today"),
        ])
        assert len(out) == 2

    def test_empty_input_is_empty_output(self):
        assert dedup_sources([]) == []

    def test_single_source_passes_through(self):
        out = dedup_sources([s("https://a.com/1")])
        assert len(out) == 1


class TestEvidenceStore:
    def test_assigns_sequential_ids(self):
        store = EvidenceStore(now=datetime.now(timezone.utc))
        store.add_sources([s("https://ex.com/a"), s("https://ex.com/b")])
        assert [e.id for e in store.items] == ["E1", "E2"]

    def test_ids_keep_incrementing_across_multiple_add_calls(self):
        store = EvidenceStore(now=datetime.now(timezone.utc))
        store.add_sources([s("https://ex.com/a")])
        store.add_sources([s("https://ex.com/b")])
        assert [e.id for e in store.items] == ["E1", "E2"]

    def test_set_text_updates_the_right_item(self):
        store = EvidenceStore(now=datetime.now(timezone.utc))
        store.add_sources([s("https://ex.com/a"), s("https://ex.com/b")])
        store.set_text("E2", "full body")
        assert store.get("E1").text == ""
        assert store.get("E2").text == "full body"

    def test_get_missing_id_returns_none(self):
        store = EvidenceStore(now=datetime.now(timezone.utc))
        assert store.get("E99") is None

    def test_set_text_on_missing_id_does_not_raise(self):
        store = EvidenceStore(now=datetime.now(timezone.utc))
        store.set_text("E99", "text")  # no-op, must not raise

    def test_snippet_carries_onto_evidence(self):
        store = EvidenceStore(now=datetime.now(timezone.utc))
        store.add_sources([Source(url="https://ex.com/a", title="T", score=0.9,
                                  domain="ex.com", snippet="Anthropic raised $2B.")])
        assert store.items[0].snippet == "Anthropic raised $2B."
