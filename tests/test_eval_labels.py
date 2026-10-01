from datetime import date

import pytest
import yaml

from signalbrief.eval.labels import (
    LabelError, build_worksheet, load_labels, seen_in_run1, write_article_texts,
)


def _capture() -> dict:
    return {
        "search_responses": {"q": {"results": [
            {"url": "https://www.a.com/1?utm_source=x", "title": 'He said "hi"',
             "published_date": "2026-07-20"},
        ]}},
        "extract_responses": {
            "https://a.com/1": {"url": "https://a.com/1", "raw_content": "body text"},
        },
        "meta": {"config_name": "ecosystem"},
    }


def test_worksheet_is_valid_yaml_and_keeps_its_instructions():
    """Rendered from a template, not yaml.safe_dump -- dumping drops every
    comment, and the comments ARE the labeling instructions."""
    text = build_worksheet(_capture(), config_name="ecosystem",
                           capture_path="evals/fixtures/ecosystem_capture.json",
                           split_date=None)

    assert "# ---- fill in: zero, one, or many events ----" in text
    parsed = yaml.safe_load(text)
    assert parsed["version"] == 1
    assert parsed["config"] == "ecosystem"


def test_worksheet_joins_on_the_canonical_url_not_the_evidence_id():
    """Evidence ids are run-scoped: E1 is a different article in run1 than in
    run2, and different again when the baseline arm disables dedup."""
    text = build_worksheet(_capture(), config_name="ecosystem",
                           capture_path="c.json", split_date=None)
    article = yaml.safe_load(text)["articles"][0]

    assert article["url_key"] == "https://a.com/1"
    assert article["url"] == "https://www.a.com/1?utm_source=x"


def test_worksheet_escapes_a_title_containing_quotes():
    text = build_worksheet(_capture(), config_name="ecosystem",
                           capture_path="c.json", split_date=None)

    assert yaml.safe_load(text)["articles"][0]["title"] == 'He said "hi"'


def test_worksheet_leaves_every_judgment_field_blank():
    text = build_worksheet(_capture(), config_name="ecosystem",
                           capture_path="c.json", split_date=None)
    event = yaml.safe_load(text)["articles"][0]["events"][0]

    assert event == {"event_id": None, "entity": None, "event_type": None,
                     "announcement_date": None, "amount": None}


def test_article_texts_are_written_under_the_canonical_url_slug(tmp_path):
    paths = write_article_texts(_capture(), tmp_path)

    assert list(paths) == ["https://a.com/1"]
    assert paths["https://a.com/1"].read_text().endswith("body text")


_VALID = """
version: 1
config: ecosystem
articles:
  - url_key: https://a.com/1
    events:
      - event_id: EV1
        entity: OpenAI
        event_type: funding
        announcement_date: 2026-07-28
        amount: "$40B"
      - event_id: EV2
        entity: OpenAI
        event_type: leadership
        announcement_date: 2026-07-28
        amount:
  - url_key: https://b.com/2
    events:
      - event_id: EV1
        entity: OpenAI
        event_type: funding
        announcement_date: 2026-07-26
        amount: "$40 billion"
  - url_key: https://c.com/3
    events: []
"""


def _write(tmp_path, text):
    path = tmp_path / "labels.yaml"
    path.write_text(text)
    return path


def test_an_article_may_carry_many_events(tmp_path):
    labels = load_labels(_write(tmp_path, _VALID))

    assert len(labels.articles["https://a.com/1"]) == 2
    assert {m.event_id for m in labels.articles["https://a.com/1"]} == {"EV1", "EV2"}


def test_an_article_may_carry_zero_events(tmp_path):
    """The only way spurious extraction can be measured."""
    labels = load_labels(_write(tmp_path, _VALID))

    assert labels.articles["https://c.com/3"] == []


def test_a_gold_event_spans_articles(tmp_path):
    labels = load_labels(_write(tmp_path, _VALID))

    assert labels.events["EV1"].url_keys == frozenset(
        {"https://a.com/1", "https://b.com/2"})


def test_gold_announcement_date_is_the_earliest_across_mentions(tmp_path):
    """Deliberately the same rule _build_event applies to predicted events, so
    the date metric compares like with like rather than penalising a convention
    difference."""
    labels = load_labels(_write(tmp_path, _VALID))

    assert labels.events["EV1"].announcement_date.isoformat() == "2026-07-26"


def test_conflicting_entity_for_one_event_id_is_an_error(tmp_path):
    text = _VALID.replace("        entity: OpenAI\n        event_type: funding\n"
                          "        announcement_date: 2026-07-26",
                          "        entity: Anthropic\n        event_type: funding\n"
                          "        announcement_date: 2026-07-26")

    with pytest.raises(LabelError, match="EV1.*entity"):
        load_labels(_write(tmp_path, text))


def test_an_unknown_event_type_is_an_error(tmp_path):
    with pytest.raises(LabelError, match="event_type"):
        load_labels(_write(tmp_path, _VALID.replace("event_type: leadership",
                                                    "event_type: stock_decline")))


def test_an_unfilled_article_is_an_error(tmp_path):
    """Distinguishes "no event here" from "not labeled yet" -- the template
    block loads as a dict of Nones, which must not pass silently as events: []."""
    text = """
version: 1
config: ecosystem
articles:
  - url_key: https://a.com/1
    events:
      - event_id:
        entity:
        event_type:
        announcement_date:
        amount:
"""
    with pytest.raises(LabelError, match="not labeled"):
        load_labels(_write(tmp_path, text))


def test_a_duplicate_url_key_is_an_error(tmp_path):
    text = _VALID + """
  - url_key: https://a.com/1
    events: []
"""
    with pytest.raises(LabelError, match="duplicate"):
        load_labels(_write(tmp_path, text))


def test_a_singleton_event_id_warns_rather_than_failing(tmp_path):
    labels = load_labels(_write(tmp_path, _VALID))

    assert any("EV2" in warning for warning in labels.warnings)


def test_seen_in_run1_is_derived_from_fixture_membership(tmp_path):
    labels = load_labels(_write(tmp_path, _VALID))
    run1 = {"extract_responses": {"https://b.com/2": {}}}

    assert seen_in_run1(labels, run1) == {"EV1"}


def test_a_url_key_absent_from_the_capture_is_an_error(tmp_path):
    """A stale worksheet would otherwise score its leftover articles as events
    the system failed to find, which reads as a model problem."""
    capture = {"extract_responses": {"https://a.com/1": {}, "https://b.com/2": {}}}

    with pytest.raises(LabelError, match="not present in the capture"):
        load_labels(_write(tmp_path, _VALID), capture=capture)


def test_validation_against_the_capture_is_optional(tmp_path):
    labels = load_labels(_write(tmp_path, _VALID))

    assert len(labels.events) == 2
