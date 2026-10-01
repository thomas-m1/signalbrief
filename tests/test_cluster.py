from datetime import date

from signalbrief.models import EventRecord
from signalbrief.pipeline.cluster import (
    _dates_compatible,
    cluster_events,
    filter_by_materiality,
    make_event_key,
)


def rec(**kwargs):
    base = dict(entity="Anthropic", event_type="funding",
                headline="Anthropic raises 2B in Series F funding round",
                claim="c", evidence_id="E1",
                announcement_date=date(2026, 7, 28),
                announcement_precision="day", materiality=0.8)
    base.update(kwargs)
    return EventRecord(**base)


class TestDatesCompatible:
    def test_identical_days_are_compatible(self):
        assert _dates_compatible(date(2026, 7, 28), "day",
                                 date(2026, 7, 28), "day") is True

    def test_a_day_apart_is_compatible(self):
        # Two outlets reporting one announcement a day apart. Both dates are
        # often `inferred` from differing publish dates, so an exact-equality
        # rule would refuse to cluster the same story.
        assert _dates_compatible(date(2026, 7, 29), "inferred",
                                 date(2026, 7, 30), "inferred") is True

    def test_far_apart_is_not_compatible(self):
        assert _dates_compatible(date(2026, 7, 1), "day",
                                 date(2026, 7, 28), "day") is False

    def test_month_precision_overlaps_a_day_inside_it(self):
        # "March 2025" and "2025-03-14" could be the same event.
        assert _dates_compatible(date(2025, 3, 1), "month",
                                 date(2025, 3, 14), "day") is True

    def test_missing_date_cannot_disprove_compatibility(self):
        # We cannot show these are different events, and splitting a real
        # cluster is the failure clustering exists to avoid.
        assert _dates_compatible(None, None, date(2026, 7, 28), "day") is True


class TestMakeEventKey:
    def test_key_is_stable_for_the_same_inputs(self):
        a = make_event_key("OpenAI", "funding", date(2026, 7, 28), "OpenAI raises $1B")
        b = make_event_key("OpenAI", "funding", date(2026, 7, 28), "OpenAI raises $1B")
        assert a == b

    def test_headline_punctuation_and_case_do_not_change_the_key(self):
        a = make_event_key("OpenAI", "funding", date(2026, 7, 28), "OpenAI Raises $1B!")
        b = make_event_key("OpenAI", "funding", date(2026, 7, 28), "openai raises 1b")
        assert a == b

    def test_different_entities_get_different_keys(self):
        a = make_event_key("OpenAI", "funding", date(2026, 7, 28), "raises $1B")
        b = make_event_key("Anthropic", "funding", date(2026, 7, 28), "raises $1B")
        assert a != b

    def test_undated_events_still_get_a_key(self):
        assert make_event_key("OpenAI", "funding", None, "h")


class TestClusterEvents:
    def test_two_outlets_on_one_event_collapse_to_one(self):
        # THE POINT OF THIS STAGE. These two survived stage 3 dedup (unigram
        # title_similarity 0.56, trigram overlap 0.0) so that they could be
        # grouped here into one Event carrying two citations.
        records = [
            rec(evidence_id="E1",
                headline="Anthropic raises 2B in Series F funding round"),
            rec(evidence_id="E2",
                headline="Anthropic closes 2B Series F round"),
        ]
        events = cluster_events(records)
        assert len(events) == 1
        assert sorted(events[0].evidence_ids) == ["E1", "E2"]
        assert len(events[0].records) == 2

    def test_different_entities_never_cluster(self):
        records = [rec(entity="Anthropic"), rec(entity="OpenAI", evidence_id="E2")]
        assert len(cluster_events(records)) == 2

    def test_different_event_types_never_cluster(self):
        records = [rec(event_type="funding"),
                   rec(event_type="launch", evidence_id="E2")]
        assert len(cluster_events(records)) == 2

    def test_unrelated_headlines_do_not_cluster(self):
        records = [
            rec(headline="Anthropic raises 2B in Series F funding round"),
            rec(evidence_id="E2", headline="Anthropic names new chief financial officer"),
        ]
        assert len(cluster_events(records)) == 2

    def test_announcement_date_is_the_earliest_across_records(self):
        # When it BECAME news. A later re-report must not push the novelty
        # bucket forward, or the same story reopens as new next run.
        records = [
            rec(evidence_id="E1", announcement_date=date(2026, 7, 30)),
            rec(evidence_id="E2", announcement_date=date(2026, 7, 28),
                headline="Anthropic closes 2B Series F round"),
        ]
        event = cluster_events(records)[0]
        assert event.announcement_date == date(2026, 7, 28)

    def test_event_date_comes_from_the_finest_precision_record(self):
        # One outlet said "March 2025", another said the exact day. Keep the day.
        records = [
            rec(evidence_id="E1", event_date=date(2025, 3, 1), date_precision="month"),
            rec(evidence_id="E2", event_date=date(2025, 3, 14), date_precision="day",
                headline="Anthropic closes 2B Series F round"),
        ]
        event = cluster_events(records)[0]
        assert event.event_date == date(2025, 3, 14)
        assert event.date_precision == "day"

    def test_materiality_is_the_max_of_its_records(self):
        records = [
            rec(evidence_id="E1", materiality=0.4),
            rec(evidence_id="E2", materiality=0.9,
                headline="Anthropic closes 2B Series F round"),
        ]
        assert cluster_events(records)[0].materiality == 0.9

    def test_output_order_is_deterministic(self):
        # The eval diffs briefs across runs; unstable ordering would read as a
        # regression that is not one.
        records = [rec(entity="OpenAI", evidence_id="E1"),
                   rec(entity="Anthropic", evidence_id="E2"),
                   rec(entity="Nebius", evidence_id="E3")]
        first = [e.entity for e in cluster_events(records)]
        second = [e.entity for e in cluster_events(records)]
        assert first == second == ["OpenAI", "Anthropic", "Nebius"]

    def test_empty_input_is_empty_output(self):
        assert cluster_events([]) == []


class TestClusterEventsBridging:
    # Live run (2026-07-31, configs/ecosystem.yaml): one real $15B
    # Anthropic financing story fragmented into THREE separate state entries
    # from a single run. Isolated pairwise headlines merged correctly, and
    # the three known "final" headlines together produced only 2 clusters --
    # meaning the real raw record set (more articles than survived to state)
    # must have included an article whose headline bridged two otherwise-
    # dissimilar headlines. Reconstructed as the minimal case below: X and Y
    # share no words (title_similarity 0.0) but Z shares half its vocabulary
    # with each (0.5 against both, the boundary of the default threshold).
    #
    # A single-pass greedy algorithm joins each record to the FIRST existing
    # cluster it matches and never revisits that decision, so Z -- the
    # bridge -- only pulls in whichever cluster was created first, and X/Y
    # never merge even though Z proves all three are one story. This is what
    # made the greedy algorithm structurally wrong, not a threshold problem:
    # 0.5 is comfortably crossed on both of Z's edges.

    X = "banks explore private credit deal"
    Y = "nexus campus texas power plant"
    Z = "banks explore private credit deal nexus campus texas power plant"

    def test_bridge_scores_confirm_the_setup(self):
        from signalbrief.text import title_similarity
        assert title_similarity(self.X, self.Y) == 0.0
        assert title_similarity(self.X, self.Z) >= 0.5
        assert title_similarity(self.Y, self.Z) >= 0.5

    def test_a_bridging_article_merges_two_otherwise_unrelated_headlines(self):
        records = [rec(evidence_id="X", headline=self.X),
                   rec(evidence_id="Y", headline=self.Y),
                   rec(evidence_id="Z", headline=self.Z)]
        events = cluster_events(records)
        assert len(events) == 1
        assert sorted(events[0].evidence_ids) == ["X", "Y", "Z"]

    def test_bridging_merge_is_order_independent(self):
        # The specific bug: greedy clustering's outcome depended on which
        # cluster existed first when the bridge was processed. Any input
        # order must now produce the same single cluster.
        for order in (["X", "Y", "Z"], ["Z", "X", "Y"], ["Y", "Z", "X"],
                     ["X", "Z", "Y"]):
            headlines = {"X": self.X, "Y": self.Y, "Z": self.Z}
            records = [rec(evidence_id=k, headline=headlines[k]) for k in order]
            assert len(cluster_events(records)) == 1, f"failed for order {order}"

    def test_without_the_bridge_the_two_unrelated_headlines_stay_split(self):
        # Sanity check the fix isn't just merging everything: absent Z, X and
        # Y (title_similarity 0.0) must remain two distinct events.
        records = [rec(evidence_id="X", headline=self.X),
                   rec(evidence_id="Y", headline=self.Y)]
        assert len(cluster_events(records)) == 2


class TestFilterByMateriality:
    def test_drops_below_the_floor_and_counts_them(self):
        high = cluster_events([rec(materiality=0.9)])
        low = cluster_events([rec(materiality=0.1, entity="OpenAI")])
        kept, dropped = filter_by_materiality(high + low, 0.3)
        assert len(kept) == 1
        assert kept[0].materiality == 0.9
        assert dropped == 1

    def test_floor_is_inclusive(self):
        events = cluster_events([rec(materiality=0.3)])
        kept, dropped = filter_by_materiality(events, 0.3)
        assert len(kept) == 1 and dropped == 0

    def test_a_zero_floor_keeps_everything(self):
        events = cluster_events([rec(materiality=0.0)])
        kept, dropped = filter_by_materiality(events, 0.0)
        assert len(kept) == 1 and dropped == 0
