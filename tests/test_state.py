from datetime import date, datetime, timezone

from signalbrief.models import Event
from signalbrief.state import SeenEvent, StateStore, state_path_for

NOW = datetime(2026, 7, 31, 12, 0, tzinfo=timezone.utc)


def event(key="k1", **kwargs):
    base = dict(key=key, entity="Anthropic", event_type="funding",
                headline="Anthropic raises 2B",
                announcement_date=date(2026, 7, 28))
    base.update(kwargs)
    return Event(**base)


def test_state_path_is_per_config():
    assert state_path_for("ecosystem").name == "ecosystem.json"
    assert state_path_for("nba").name == "nba.json"


class TestStateStore:
    def test_a_missing_file_starts_empty_rather_than_raising(self, tmp_path):
        # First ever run for a config. Must not need a setup step.
        store = StateStore(tmp_path / "new.json")
        assert store.seen == []

    def test_records_and_reads_back_within_one_instance(self, tmp_path):
        store = StateStore(tmp_path / "s.json")
        store.record(event(), NOW)
        assert store.get("k1").entity == "Anthropic"

    def test_survives_a_save_load_roundtrip(self, tmp_path):
        path = tmp_path / "nested" / "s.json"
        store = StateStore(path)
        store.record(event(), NOW)
        store.save()

        reloaded = StateStore(path)
        assert reloaded.get("k1").headline == "Anthropic raises 2B"
        assert reloaded.get("k1").first_seen == NOW

    def test_unknown_key_returns_none(self, tmp_path):
        assert StateStore(tmp_path / "s.json").get("nope") is None

    def test_recording_the_same_key_twice_keeps_the_first_seen_time(self, tmp_path):
        # first_seen means FIRST. Overwriting it would make an event look new
        # forever in the audit trail.
        later = datetime(2026, 8, 7, 12, 0, tzinfo=timezone.utc)
        store = StateStore(tmp_path / "s.json")
        store.record(event(), NOW)
        store.record(event(), later)
        assert store.get("k1").first_seen == NOW
        assert len(store.seen) == 1

    def test_save_creates_parent_directories(self, tmp_path):
        path = tmp_path / "a" / "b" / "s.json"
        StateStore(path).save()
        assert path.exists()

    def test_written_json_is_human_readable(self, tmp_path):
        # It gets committed and reviewed in diffs; one line of dense JSON
        # would defeat the reason for choosing a file over a database.
        path = tmp_path / "s.json"
        store = StateStore(path)
        store.record(event(), NOW)
        store.save()
        assert "\n" in path.read_text()
        assert "Anthropic" in path.read_text()

    def test_a_corrupt_state_file_does_not_kill_the_run(self, tmp_path):
        # Losing memory degrades to "everything looks new", which is bad but
        # recoverable. Crashing loses the brief entirely.
        path = tmp_path / "s.json"
        path.write_text("{not json")
        assert StateStore(path).seen == []

    def test_seen_events_serialize_without_the_full_event(self, tmp_path):
        # State holds identity, not payload -- records[] and evidence would
        # grow the file without bound.
        store = StateStore(tmp_path / "s.json")
        store.record(event(), NOW)
        assert set(SeenEvent.model_fields) == {
            "key", "entity", "event_type", "announcement_date", "headline",
            "first_seen",
        }
