from datetime import datetime, timezone

from signalbrief.eval.scorer import predictions_from_events
from signalbrief.models import Event, Source
from signalbrief.pipeline.evidence import EvidenceStore, dedup_sources


def _store(sources):
    store = EvidenceStore(now=datetime.now(timezone.utc))
    store.add_sources(dedup_sources(sources))
    return store


def test_evidence_ids_denote_different_articles_in_run1_and_run2():
    """The defect that forced labels onto url_key. E1 is not a stable name for
    an article: it is a position in one run's dedup-sorted list."""
    full = [Source(url="https://a.com/1", title="Alpha raises", score=0.9),
            Source(url="https://b.com/2", title="Beta ships", score=0.8)]
    run2, run1 = _store(full), _store(full[1:])

    assert run2.get("E1").source.url == "https://a.com/1"
    assert run1.get("E1").source.url == "https://b.com/2"


def test_predictions_resolve_ids_through_the_runs_own_table():
    run1_table = {"E1": "https://b.com/2"}
    event = Event(key="k", entity="Beta", headline="Beta ships",
                  evidence_ids=["E1", "E1"])

    predictions = predictions_from_events([event], run1_table)

    assert predictions[0].url_keys == frozenset({"https://b.com/2"})
