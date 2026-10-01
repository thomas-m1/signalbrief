from datetime import date

import pytest

from signalbrief.eval.fixtures import (
    FixtureMiss, assert_no_misses, filter_to_extractable, propose_split_date,
    publish_histogram, split_by_publish_date,
)


def _capture() -> dict:
    return {
        "planned_queries": ["openai funding", "anthropic launch"],
        "search_responses": {
            "openai funding": {"results": [
                {"url": "https://www.a.com/1?utm_source=x", "published_date": "2026-07-20"},
                {"url": "https://b.com/2", "published_date": "2026-07-30"},
                {"url": "https://never-extracted.com/9", "published_date": "2026-07-21"},
            ]},
            "anthropic launch": {"results": [
                {"url": "https://c.com/3", "published_date": None},
            ]},
        },
        "extract_responses": {
            "https://a.com/1": {"url": "https://a.com/1", "raw_content": "one"},
            "https://b.com/2": {"url": "https://b.com/2", "raw_content": "two"},
            "https://c.com/3": {"url": "https://c.com/3", "raw_content": "three"},
        },
    }


def test_search_results_without_extracted_text_are_dropped():
    """run1 re-ranks against an earlier `today`, so it can select an article the
    capture never extracted. Filtering to the extractable set is what makes the
    zero-miss invariant hold by construction rather than by luck."""
    filtered = filter_to_extractable(_capture())

    urls = [r["url"] for r in filtered["search_responses"]["openai funding"]["results"]]
    assert "https://never-extracted.com/9" not in urls
    assert len(urls) == 2
    assert filtered["meta"]["unextracted_dropped"] == 1


def test_split_puts_pre_cutoff_articles_in_run1_and_everything_in_run2():
    run1, run2 = split_by_publish_date(_capture(), date(2026, 7, 25))

    run1_urls = {r["url"] for r in run1["search_responses"]["openai funding"]["results"]}
    run2_urls = {r["url"] for r in run2["search_responses"]["openai funding"]["results"]}
    assert run1_urls == {"https://www.a.com/1?utm_source=x"}
    assert run2_urls == {"https://www.a.com/1?utm_source=x", "https://b.com/2"}


def test_a_result_with_no_publish_date_goes_to_run2_only():
    """We cannot claim it existed before the cutoff, so it is not evidence run1
    could have seen."""
    run1, run2 = split_by_publish_date(_capture(), date(2026, 7, 25))

    assert run1["search_responses"]["anthropic launch"]["results"] == []
    assert len(run2["search_responses"]["anthropic launch"]["results"]) == 1
    assert run1["meta"]["undated_excluded"] == 1


def test_run1_extract_responses_are_filtered_to_surviving_urls():
    run1, _ = split_by_publish_date(_capture(), date(2026, 7, 25))

    assert set(run1["extract_responses"]) == {"https://a.com/1"}


def test_planned_queries_are_identical_in_both_halves():
    run1, run2 = split_by_publish_date(_capture(), date(2026, 7, 25))

    assert run1["planned_queries"] == run2["planned_queries"] == [
        "openai funding", "anthropic launch"]


def test_histogram_counts_each_canonical_url_once():
    """The same article surfaces under several queries; counting occurrences
    would overstate a day and push the proposed split to the wrong date."""
    capture = _capture()
    capture["search_responses"]["anthropic launch"]["results"].append(
        {"url": "https://b.com/2", "published_date": "2026-07-30"})

    histogram = publish_histogram(capture)

    assert histogram[date(2026, 7, 30)] == 1


def test_propose_split_date_leaves_a_fresh_slice_and_stays_inside_the_window():
    histogram = {date(2026, 7, 20): 10, date(2026, 7, 29): 5, date(2026, 7, 30): 5}

    proposed = propose_split_date(histogram, captured_at=date(2026, 7, 31))

    assert proposed == date(2026, 7, 28)
    assert (date(2026, 7, 31) - proposed).days < 7


def test_assert_no_misses_raises_with_the_offending_keys():
    class Client:
        misses = ["https://a.com/1"]

    with pytest.raises(FixtureMiss, match="https://a.com/1"):
        assert_no_misses(Client(), "run2")
