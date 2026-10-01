from datetime import date

import pytest

from signalbrief.eval.labels import GoldEvent, LabelSet, Mention
from signalbrief.eval.scorer import Prediction, match_events, score


def _gold(event_id, urls, announcement=None, entity="OpenAI", event_type="funding"):
    return GoldEvent(event_id=event_id, entity=entity, event_type=event_type,
                     announcement_date=announcement, url_keys=frozenset(urls))


def _pred(index, urls, announcement=None, status="new",
          entity="OpenAI", event_type="funding"):
    return Prediction(index=index, url_keys=frozenset(urls),
                      announcement_date=announcement, entity=entity,
                      event_type=event_type, status=status)


def _labels(gold_events, extra_articles=()):
    articles = {}
    for event in gold_events:
        for url in event.url_keys:
            articles.setdefault(url, []).append(Mention(
                url_key=url, event_id=event.event_id, entity=event.entity,
                event_type=event.event_type,
                announcement_date=event.announcement_date, amount=None))
    for url in extra_articles:
        articles[url] = []
    return LabelSet(articles=articles,
                    events={e.event_id: e for e in gold_events})


def test_perfect_clustering_scores_one():
    gold = [_gold("EV1", {"a", "b"}), _gold("EV2", {"c"})]
    predictions = [_pred(0, {"a", "b"}), _pred(1, {"c"})]

    result = score(_labels(gold), predictions, seen_in_run1=set())

    assert result["cluster_f1"] == 1.0
    assert result["cluster_precision"] == 1.0
    assert result["cluster_recall"] == 1.0


def test_a_fragmented_cluster_costs_recall_not_precision():
    """One real event split across two predicted events: every link it should
    have produced is missing, but no wrong link was created."""
    gold = [_gold("EV1", {"a", "b", "c"})]
    predictions = [_pred(0, {"a", "b"}), _pred(1, {"c"})]

    result = score(_labels(gold), predictions, seen_in_run1=set())

    assert result["cluster_precision"] == 1.0
    assert result["cluster_recall"] < 1.0
    assert result["fragmentation"] == 1


def test_a_merged_cluster_costs_precision_not_recall():
    gold = [_gold("EV1", {"a", "b"}), _gold("EV2", {"c"})]
    predictions = [_pred(0, {"a", "b", "c"})]

    result = score(_labels(gold), predictions, seen_in_run1=set())

    assert result["cluster_recall"] == 1.0
    assert result["cluster_precision"] < 1.0
    assert result["conflation"] == 1


def test_an_article_carrying_two_events_is_scored_on_both():
    """Overlapping clusters: article `a` belongs to EV1 and EV2. Pairwise link
    scoring handles this without special-casing; article-level pairwise cannot."""
    gold = [_gold("EV1", {"a", "b"}), _gold("EV2", {"a", "c"}, event_type="launch")]
    predictions = [_pred(0, {"a", "b"}), _pred(1, {"a", "c"}, event_type="launch")]

    result = score(_labels(gold), predictions, seen_in_run1=set())

    assert result["cluster_f1"] == 1.0
    assert result["mention_coverage"] == 1.0


def test_a_zero_event_article_producing_a_prediction_is_spurious():
    gold = [_gold("EV1", {"a"})]
    predictions = [_pred(0, {"a"}), _pred(1, {"z"})]

    result = score(_labels(gold, extra_articles={"z"}), predictions,
                   seen_in_run1=set())

    assert result["spurious_events"] == 1


def test_a_missed_event_costs_mention_coverage():
    gold = [_gold("EV1", {"a", "b"}), _gold("EV2", {"c"})]
    predictions = [_pred(0, {"a", "b"})]

    result = score(_labels(gold), predictions, seen_in_run1=set())

    assert result["mention_coverage"] == 2 / 3
    assert result["detection_recall"] == 0.5


def test_novelty_false_positive_counts_a_repeat_reported_as_new():
    gold = [_gold("EV1", {"a"}), _gold("EV2", {"b"})]
    predictions = [_pred(0, {"a"}, status="new"),
                   _pred(1, {"b"}, status="new")]

    result = score(_labels(gold), predictions, seen_in_run1={"EV1"})

    assert result["novelty_false_positive_rate"] == 1.0
    assert result["novelty_recall"] == 1.0


def test_novelty_suppression_scores_zero_false_positives():
    gold = [_gold("EV1", {"a"}), _gold("EV2", {"b"})]
    predictions = [_pred(0, {"a"}, status="already_reported"),
                   _pred(1, {"b"}, status="new")]

    result = score(_labels(gold), predictions, seen_in_run1={"EV1"})

    assert result["novelty_false_positive_rate"] == 0.0
    assert result["novelty_recall"] == 1.0


def test_date_accuracy_buckets_by_tolerance():
    gold = [_gold("EV1", {"a"}, announcement=date(2026, 7, 28)),
            _gold("EV2", {"b"}, announcement=date(2026, 7, 28)),
            _gold("EV3", {"c"}, announcement=date(2026, 7, 28))]
    predictions = [_pred(0, {"a"}, announcement=date(2026, 7, 28)),
                   _pred(1, {"b"}, announcement=date(2026, 7, 29)),
                   _pred(2, {"c"}, announcement=date(2026, 7, 20))]

    result = score(_labels(gold), predictions, seen_in_run1=set())

    assert result["date_exact"] == 1 / 3
    assert result["date_within_1d"] == 2 / 3
    assert result["date_within_3d"] == 2 / 3


def test_empty_labels_and_empty_predictions_score_one_not_zero():
    """Nothing to find and nothing found is agreement, not total failure. A
    zero here would poison the median for an arm that legitimately produced
    nothing."""
    result = score(LabelSet(articles={}, events={}), [], seen_in_run1=set())

    assert result["cluster_f1"] == 1.0


def test_the_matcher_is_stable_under_input_permutation():
    """Small article sets tie constantly: both predictions share exactly one of
    EV1's two articles, so both score 1/2. Without a total order the winner
    falls out of iteration order, the scorer stops being reproducible, and the
    deterministic-metrics invariant trips on scorer noise instead of the real
    upstream bug it exists to catch."""
    gold = [_gold("EV1", {"a", "b"})]
    forward = [_pred(0, {"a", "x"}), _pred(1, {"b", "y"})]
    reversed_order = [_pred(1, {"b", "y"}), _pred(0, {"a", "x"})]

    first = match_events(gold, forward)
    second = match_events(gold, reversed_order)

    assert [(m.gold.event_id, m.prediction.index) for m in first] == \
           [(m.gold.event_id, m.prediction.index) for m in second]
    assert first[0].prediction.index == 0


def test_gold_ids_break_ties_numerically_not_lexicographically():
    """EV2 must beat EV10. Plain string sort gets this backwards."""
    gold = [_gold("EV10", {"a"}), _gold("EV2", {"a"})]
    predictions = [_pred(0, {"a"})]

    matches = match_events(gold, predictions)

    assert matches[0].gold.event_id == "EV2"
