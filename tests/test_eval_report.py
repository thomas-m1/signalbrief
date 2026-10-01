import pytest

from signalbrief.eval.report import (
    Stat, aggregate, assert_deterministic, render, verdict,
)


def test_aggregate_reports_median_and_range():
    assert aggregate([0.79, 0.85, 0.82]) == Stat(median=0.82, low=0.79, high=0.85)


def test_overlapping_ranges_are_inside_the_noise_band():
    """Stated before the table is read, so it cannot be adjusted after seeing
    which way the numbers fell."""
    treatment = Stat(median=0.82, low=0.79, high=0.85)
    baseline = Stat(median=0.78, low=0.74, high=0.80)

    assert verdict(treatment, baseline) == "inside noise band"


def test_separated_ranges_count_as_real():
    treatment = Stat(median=0.90, low=0.88, high=0.92)
    baseline = Stat(median=0.60, low=0.55, high=0.65)

    assert verdict(treatment, baseline) == "real"


def test_a_deterministic_metric_that_varies_aborts():
    """Something upstream of the first LLM call is not actually deterministic.
    That is a bug worth failing on, not a number worth averaging."""
    trials = [
        {"arm": "treatment", "metrics": {"articles_retrieved": 20}},
        {"arm": "treatment", "metrics": {"articles_retrieved": 19}},
    ]

    with pytest.raises(AssertionError, match="articles_retrieved"):
        assert_deterministic(trials, ["articles_retrieved"])


def test_degradations_render_as_two_rows_not_one_aggregate():
    """Most `retrieve: no results` degradations are a fixture-methodology
    artifact (queries filtered down to the labeled corpus), not live
    failures. Combining them with real failures overstates unreliability."""
    trials = [{"arm": "treatment", "repeat": 1,
               "metrics": {"degradations_real": 1,
                           "degradations_retrieve_filtered": 10,
                           "articles_retrieved": 20}}]

    markdown = render(trials, cfg=None, meta={}, labels=None)

    assert "Degradations (real failures)" in markdown
    assert "Degradations (retrieve, filtered by corpus scope)" in markdown
    assert "| Degradations |" not in markdown


def test_the_cost_row_never_renders_a_dollar_figure():
    """No author-supplied price with a source exists, and inventing one would
    violate the repo's rule against fabricated metrics."""
    trials = [{"arm": "treatment", "repeat": 1,
               "metrics": {"input_tokens": 1000, "output_tokens": 500,
                           "latency_ms": 1200, "cluster_f1": 0.8,
                           "articles_retrieved": 20}}]

    markdown = render(trials, cfg=None, meta={}, labels=None)

    assert "$" not in markdown
    assert "1000" in markdown or "1,000" in markdown


def test_the_report_carries_no_internal_process_vocabulary():
    """RESULTS.md is read by people who never saw how the project was run;
    phase and gate numbers from a build plan mean nothing to them."""
    trials = [{"arm": "treatment", "repeat": 1,
               "metrics": {"articles_retrieved": 20}}]

    markdown = render(trials, cfg=None, meta={}, labels=None)

    for term in ("Phase ", "Gate ", "submission", "budget"):
        assert term not in markdown, term
