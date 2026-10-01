from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from itertools import combinations

from signalbrief.eval.labels import GoldEvent, LabelSet
from signalbrief.models import Event
from signalbrief.text import canonicalize_url


@dataclass(frozen=True)
class Prediction:
    """One predicted event, reduced to what scoring needs."""

    index: int
    url_keys: frozenset[str]
    announcement_date: date | None
    entity: str
    event_type: str
    status: str


@dataclass(frozen=True)
class Match:
    gold: GoldEvent
    prediction: Prediction
    jaccard: float


def predictions_from_events(events: list[Event],
                            id_to_url: dict[str, str]) -> list[Prediction]:
    """Resolve evidence ids to canonical URLs using the producing run's table.

    Evidence ids are run-scoped -- E1 names a different article in run1 than in
    run2, and different again when the baseline disables dedup -- so a persisted
    event's evidence_ids are uninterpretable without the table from the run that
    produced them. A set, because one article can contribute two records to a
    cluster and two ids can canonicalize to one URL.
    """
    predictions = []
    for index, event in enumerate(events):
        urls = {canonicalize_url(id_to_url[eid])
                for eid in event.evidence_ids if eid in id_to_url}
        predictions.append(Prediction(
            index=index,
            url_keys=frozenset(urls),
            announcement_date=event.announcement_date,
            entity=event.entity,
            event_type=event.event_type,
            status=event.status,
        ))
    return predictions


def _gold_order(event_id: str) -> tuple[int, str]:
    """Length first, so EV2 orders before EV10."""
    return len(event_id), event_id


def match_events(gold: list[GoldEvent],
                 predictions: list[Prediction]) -> list[Match]:
    """Greedy 1-1 matching by Jaccard over article sets, totally ordered.

    Equal Jaccard scores are routine at this corpus size -- two predictions each
    sharing one article with the same two-article gold event both score 1/2 --
    so the tie-break chain is what makes the scorer reproducible at all:

      1. Jaccard descending
      2. intersection size descending  (a bigger overlap beats the same ratio
         computed over smaller sets)
      3. gold id ascending by (length, text)
      4. prediction index ascending, which cluster_events already guarantees is
         deterministic

    Keys 3 and 4 are unique per pair, so no tie survives the chain.
    """
    candidates = []
    for event in gold:
        for prediction in predictions:
            shared = event.url_keys & prediction.url_keys
            if not shared:
                continue
            union = event.url_keys | prediction.url_keys
            jaccard = len(shared) / len(union)
            candidates.append((
                -jaccard, -len(shared), _gold_order(event.event_id),
                prediction.index, event, prediction, jaccard,
            ))
    candidates.sort(key=lambda row: row[:4])

    matches: list[Match] = []
    used_gold: set[str] = set()
    used_predictions: set[int] = set()
    for *_, event, prediction, jaccard in candidates:
        if event.event_id in used_gold or prediction.index in used_predictions:
            continue
        used_gold.add(event.event_id)
        used_predictions.add(prediction.index)
        matches.append(Match(gold=event, prediction=prediction, jaccard=jaccard))
    return matches


def _links(clusters: list[frozenset[str]]) -> set[frozenset[str]]:
    """Every unordered article pair co-occurring in some cluster.

    Overlap-safe: an article in two events contributes links to both, and the
    set collapses a pair produced by more than one cluster.
    """
    links: set[frozenset[str]] = set()
    for members in clusters:
        for pair in combinations(sorted(members), 2):
            links.add(frozenset(pair))
    return links


def _prf(predicted: set, actual: set) -> tuple[float, float, float]:
    """Nothing predicted and nothing expected is agreement, not failure.

    Returning 0.0 there would poison the median for an arm that legitimately
    produced nothing.
    """
    if not predicted and not actual:
        return 1.0, 1.0, 1.0
    if not predicted or not actual:
        return 0.0, 0.0, 0.0
    true_positives = len(predicted & actual)
    precision = true_positives / len(predicted)
    recall = true_positives / len(actual)
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    return precision, recall, f1


def score(labels: LabelSet, predictions: list[Prediction],
          seen_in_run1: set[str]) -> dict[str, float]:
    """All label-scored metrics for one execution."""
    gold = list(labels.events.values())
    matches = match_events(gold, predictions)

    precision, recall, f1 = _prf(
        _links([p.url_keys for p in predictions]),
        _links([g.url_keys for g in gold]),
    )

    matched_gold = {m.gold.event_id for m in matches}
    matched_predictions = {m.prediction.index for m in matches}

    covered = 0
    total_mentions = 0
    by_gold = {m.gold.event_id: m for m in matches}
    for event in gold:
        for url_key in event.url_keys:
            total_mentions += 1
            match = by_gold.get(event.event_id)
            if match and url_key in match.prediction.url_keys:
                covered += 1

    zero_event_urls = {url for url, mentions in labels.articles.items()
                       if not mentions}
    spurious_from_empty = sum(
        1 for p in predictions if p.url_keys & zero_event_urls)

    repeats = [m for m in matches if m.gold.event_id in seen_in_run1]
    fresh = [m for m in matches if m.gold.event_id not in seen_in_run1]
    wrongly_new = sum(1 for m in repeats if m.prediction.status == "new")
    correctly_new = sum(1 for m in fresh if m.prediction.status == "new")

    dated = [m for m in matches
             if m.gold.announcement_date and m.prediction.announcement_date]
    gaps = [abs((m.prediction.announcement_date - m.gold.announcement_date).days)
            for m in dated]

    def share(count: int, total: int) -> float:
        return count / total if total else 0.0

    return {
        "cluster_precision": precision,
        "cluster_recall": recall,
        "cluster_f1": f1,
        "detection_precision": share(len(matched_predictions), len(predictions)),
        "detection_recall": share(len(matched_gold), len(gold)),
        "mean_jaccard": share(sum(m.jaccard for m in matches), len(matches)),
        "fragmentation": sum(
            1 for g in gold
            if len([p for p in predictions if p.url_keys & g.url_keys]) > 1),
        "conflation": sum(
            1 for p in predictions
            if len([g for g in gold if g.url_keys & p.url_keys]) > 1),
        "mention_coverage": share(covered, total_mentions),
        "spurious_events": len(predictions) - len(matched_predictions),
        "spurious_from_zero_event_articles": spurious_from_empty,
        "novelty_false_positive_rate": share(wrongly_new, len(repeats)),
        "novelty_recall": share(correctly_new, len(fresh)),
        "date_exact": share(sum(1 for g in gaps if g == 0), len(gaps)),
        "date_within_1d": share(sum(1 for g in gaps if g <= 1), len(gaps)),
        "date_within_3d": share(sum(1 for g in gaps if g <= 3), len(gaps)),
        "gold_events": len(gold),
        "predicted_events": len(predictions),
    }
