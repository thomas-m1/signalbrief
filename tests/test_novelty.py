from datetime import date, datetime, timezone

from signalbrief.models import Event
from signalbrief.pipeline.novelty import classify_novelty
from signalbrief.state import StateStore

NOW = datetime(2026, 7, 31, 12, 0, tzinfo=timezone.utc)


def event(key="k1", headline="Anthropic raises 2B in Series F funding round",
          **kwargs):
    base = dict(key=key, entity="Anthropic", event_type="funding",
                headline=headline, announcement_date=date(2026, 7, 28))
    base.update(kwargs)
    return Event(**base)


class TestClassifyNovelty:
    def test_an_unseen_event_is_new(self, tmp_path):
        events = [event()]
        classify_novelty(events, StateStore(tmp_path / "s.json"), NOW)
        assert events[0].status == "new"

    def test_a_new_event_is_recorded_so_the_next_run_suppresses_it(self, tmp_path):
        state = StateStore(tmp_path / "s.json")
        classify_novelty([event()], state, NOW)
        assert state.get("k1") is not None

    def test_an_exact_key_match_is_already_reported(self, tmp_path):
        # THE CORE OF THE TRACKER. Run 2 must not repeat run 1.
        state = StateStore(tmp_path / "s.json")
        classify_novelty([event()], state, NOW)

        second_run = [event()]
        classify_novelty(second_run, state, NOW)
        assert second_run[0].status == "already_reported"

    def test_first_seen_carries_the_original_time_not_this_run(self, tmp_path):
        later = datetime(2026, 8, 7, 12, 0, tzinfo=timezone.utc)
        state = StateStore(tmp_path / "s.json")
        classify_novelty([event()], state, NOW)

        second_run = [event()]
        classify_novelty(second_run, state, later)
        assert second_run[0].first_seen == NOW

    def test_a_reworded_headline_is_updated_not_new(self, tmp_path):
        # The novelty false positive the eval scores. A different key, but
        # plainly the same story.
        state = StateStore(tmp_path / "s.json")
        classify_novelty([event()], state, NOW)

        second_run = [event(key="k2", headline="Anthropic closes 2B Series F round")]
        classify_novelty(second_run, state, NOW)
        assert second_run[0].status == "updated"

    def test_an_updated_event_is_also_recorded(self, tmp_path):
        # Otherwise it stays "updated" forever instead of settling down.
        state = StateStore(tmp_path / "s.json")
        classify_novelty([event()], state, NOW)
        classify_novelty([event(key="k2", headline="Anthropic closes 2B Series F round")],
                         state, NOW)
        assert state.get("k2") is not None

    def test_a_different_entity_is_new_even_with_a_similar_headline(self, tmp_path):
        state = StateStore(tmp_path / "s.json")
        classify_novelty([event()], state, NOW)

        second = [event(key="k2", entity="OpenAI")]
        classify_novelty(second, state, NOW)
        assert second[0].status == "new"

    def test_a_different_event_type_with_a_dissimilar_headline_is_new(self, tmp_path):
        # event_type alone no longer gates the match (see
        # TestLiveDoubleRunDuplicates below) -- it's headline dissimilarity doing
        # the separating here, not the differing type label.
        state = StateStore(tmp_path / "s.json")
        classify_novelty([event()], state, NOW)

        second = [event(key="k2", event_type="launch",
                        headline="OpenAI ships a new reasoning model")]
        classify_novelty(second, state, NOW)
        assert second[0].status == "new"

    def test_the_same_story_months_later_is_new_again(self, tmp_path):
        # Outside the day window, this is a genuinely separate funding round,
        # not a repeat of the old one.
        state = StateStore(tmp_path / "s.json")
        classify_novelty([event()], state, NOW)

        second = [event(key="k2", announcement_date=date(2027, 3, 1))]
        classify_novelty(second, state, NOW)
        assert second[0].status == "new"

    def test_an_undated_event_does_not_crash_the_fuzzy_match(self, tmp_path):
        state = StateStore(tmp_path / "s.json")
        classify_novelty([event(announcement_date=None)], state, NOW)
        second = [event(key="k2", announcement_date=None)]
        classify_novelty(second, state, NOW)
        assert second[0].status in {"updated", "already_reported"}

    def test_empty_input_does_not_raise(self, tmp_path):
        classify_novelty([], StateStore(tmp_path / "s.json"), NOW)


class TestLiveDoubleRunDuplicates:
    # Real headline pairs from a live double-run on configs/ecosystem.yaml,
    # 2026-07-31. Both were misclassified "new" on run 2 despite being
    # reports of stories run 1 had already recorded -- title_similarity
    # scored them 0.385 and 0.357 respectively, below the 0.5 default
    # threshold at the time. This is the novelty false-positive rate the
    # spec calls the tracker's cardinal sin, observed live, not hypothetical.

    def test_claude_opus_5_reworded_headline_is_recognized_as_the_same_story(
        self, tmp_path
    ):
        state = StateStore(tmp_path / "s.json")
        classify_novelty(
            [event(key="run1",
                  headline="Anthropic Launches Claude Opus 5: Smarter, "
                           "Faster and Half the Price")],
            state, NOW)

        run2 = [event(key="run2", headline="Anthropic launches Claude Opus 5 AI model")]
        classify_novelty(run2, state, NOW)
        assert run2[0].status != "new"

    def test_pentagon_contract_reworded_headline_is_recognized_as_the_same_story(
        self, tmp_path
    ):
        state = StateStore(tmp_path / "s.json")
        classify_novelty(
            [event(key="run1", event_type="legal",
                  headline="Pentagon terminates Anthropic defense contract "
                           "amid AI safeguards dispute")],
            state, NOW)

        run2 = [event(key="run2", event_type="legal",
                      headline="Anthropic loses $200 million Pentagon "
                               "contract after AI safety dispute")]
        classify_novelty(run2, state, NOW)
        assert run2[0].status != "new"

    def test_event_type_mismatch_alone_does_not_block_a_near_identical_headline(
        self, tmp_path
    ):
        # A follow-up live run, same day: the BYTE-IDENTICAL headline
        # "Anthropic Launches $200 Million Fund to Study How Economies Can
        # Adapt to AI Disruption" was extracted as event_type="launch" in one
        # run and event_type="funding" in the next -- the same real story,
        # inconsistently labeled by the model across two separate extraction
        # calls (a genuine boundary case: is committing capital to an
        # external fund "funding" or a "launch"?). The old exact-type gate
        # blocked the match entirely and the story reappeared as "New".
        state = StateStore(tmp_path / "s.json")
        classify_novelty(
            [event(key="run1", event_type="launch",
                  headline="Anthropic Launches $200 Million Fund to Study "
                           "How Economies Can Adapt to AI Disruption")],
            state, NOW)

        run2 = [event(key="run2", event_type="funding",
                      headline="Anthropic Launches $200 Million Fund to Study "
                               "How Economies Can Adapt to AI Disruption")]
        classify_novelty(run2, state, NOW)
        assert run2[0].status != "new"
