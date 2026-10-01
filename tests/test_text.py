from datetime import date

from signalbrief.text import (
    canonicalize_url,
    domain_of,
    find_amounts,
    find_dates,
    jaccard,
    normalize_amount,
    normalize_date,
    parse_date_with_precision,
    shingles,
    title_similarity,
)


class TestCanonicalizeUrl:
    def test_strips_tracking_params(self):
        assert canonicalize_url(
            "https://ex.com/a?utm_source=x&id=7&fbclid=z"
        ) == "https://ex.com/a?id=7"

    def test_strips_fragment_and_trailing_slash(self):
        assert canonicalize_url("https://ex.com/a/#top") == "https://ex.com/a"

    def test_lowercases_host_and_drops_www(self):
        assert canonicalize_url("https://WWW.Ex.com/A") == "https://ex.com/A"

    def test_sorts_query_params(self):
        assert canonicalize_url("https://ex.com/a?b=2&a=1") == "https://ex.com/a?a=1&b=2"

    def test_path_case_is_preserved(self):
        # Paths are case-sensitive; only the host is not.
        assert canonicalize_url("https://ex.com/CaseMatters") == "https://ex.com/CaseMatters"

    def test_keeps_a_param_merely_starting_with_ref(self):
        # "ref" is a tracking param; "reference" is not. Prefix matching here
        # would silently merge two genuinely different URLs.
        assert "reference=9" in canonicalize_url("https://ex.com/a?reference=9")

    def test_two_syndications_of_one_article_collapse_to_one_key(self):
        a = canonicalize_url("https://www.Ex.com/story/?utm_campaign=x#lead")
        b = canonicalize_url("https://ex.com/story")
        assert a == b


class TestSimilarity:
    def test_jaccard_identical(self):
        assert jaccard({"a", "b"}, {"a", "b"}) == 1.0

    def test_jaccard_disjoint(self):
        assert jaccard({"a"}, {"b"}) == 0.0

    def test_jaccard_empty_is_zero(self):
        assert jaccard(set(), {"a"}) == 0.0

    def test_shingles_ignore_punctuation_and_case(self):
        assert shingles("Hello, World!", n=2) == shingles("hello world", n=2)

    def test_shingles_shorter_than_n_do_not_vanish(self):
        assert shingles("short", n=5) == {"short"}

    def test_shingles_of_empty_string_is_empty(self):
        assert shingles("", n=2) == set()

    def test_title_similarity_catches_reworded_headline(self):
        a = "Anthropic raises $2B in Series F funding round"
        b = "Anthropic closes $2B Series F round"
        assert title_similarity(a, b) > 0.3

    def test_title_similarity_separates_different_events(self):
        a = "Anthropic raises $2B in Series F funding"
        b = "OpenAI launches new reasoning model"
        assert title_similarity(a, b) < 0.15

    def test_independently_worded_coverage_of_one_live_event_scores_low(self):
        # Two real headlines, live double-run on configs/ecosystem.yaml,
        # 2026-07-31 -- one Anthropic launch story covered by two outlets.
        # Measured 0.385, comfortably above novelty's 0.35 threshold but
        # below the old 0.5, which is why that pair was missed as a repeat.
        # This pin protects the 0.35 calibration: if title_similarity's
        # algorithm changes and this score drops, novelty's threshold needs
        # revisiting too.
        a = "Anthropic launches Claude Opus 5 AI model"
        b = "Anthropic Launches Claude Opus 5: Smarter, Faster and Half the Price"
        assert title_similarity(a, b) > 0.35


class TestAmounts:
    def test_suffix_millions(self):
        assert normalize_amount("$200M") == 200_000_000

    def test_words_millions(self):
        assert normalize_amount("200 million") == 200_000_000

    def test_full_digits_with_commas(self):
        assert normalize_amount("$200,000,000") == 200_000_000

    def test_billions_with_decimal(self):
        assert normalize_amount("$1.5B") == 1_500_000_000

    def test_non_amount_returns_none(self):
        assert normalize_amount("no money here") is None

    def test_bare_year_is_not_an_amount(self):
        # Without this, every "in 2026" would read as a $2026 claim.
        assert normalize_amount("announced in 2026") is None

    def test_all_three_spellings_agree(self):
        # This is what makes mechanical verification work across outlets that
        # each write the same figure differently.
        assert (normalize_amount("$200M")
                == normalize_amount("200 million")
                == normalize_amount("$200,000,000"))

    def test_find_amounts_in_prose(self):
        text = "The round was $200M, up from $50 million last year."
        assert find_amounts(text) == {200_000_000, 50_000_000}

    def test_find_amounts_ignores_years(self):
        assert find_amounts("Founded in 2021, it grew through 2026.") == set()


class TestDates:
    def test_iso(self):
        assert normalize_date("2026-08-06") == date(2026, 8, 6)

    def test_us_long_form(self):
        assert normalize_date("Aug 6, 2026") == date(2026, 8, 6)

    def test_day_first_long_form(self):
        assert normalize_date("6 August 2026") == date(2026, 8, 6)

    def test_garbage_returns_none(self):
        assert normalize_date("not a date") is None

    def test_none_input_returns_none(self):
        assert normalize_date(None) is None

    def test_find_dates_in_prose(self):
        assert date(2026, 8, 6) in find_dates("Announced on 2026-08-06 by the company.")

    def test_find_dates_across_formats(self):
        found = find_dates("Filed Aug 6, 2026 and confirmed on 2026-08-07.")
        assert date(2026, 8, 6) in found
        assert date(2026, 8, 7) in found


class TestDatePrecision:
    def test_full_date_is_day_precision(self):
        assert parse_date_with_precision("2026-08-06") == (date(2026, 8, 6), "day")

    def test_long_form_dates_are_day_precision(self):
        assert parse_date_with_precision("Aug 6, 2026") == (date(2026, 8, 6), "day")
        assert parse_date_with_precision("6 August 2026") == (date(2026, 8, 6), "day")

    def test_month_and_year_anchors_to_first_of_month(self):
        assert parse_date_with_precision("March 2025") == (date(2025, 3, 1), "month")
        assert parse_date_with_precision("2025-03") == (date(2025, 3, 1), "month")

    def test_bare_year_anchors_to_january_first(self):
        assert parse_date_with_precision("2027") == (date(2027, 1, 1), "year")

    def test_text_without_a_year_cannot_be_placed(self):
        # No year means no bucket. Returning a date here would invent one.
        for text in ("March", "Q3 2026", "not a date", "", None):
            assert parse_date_with_precision(text) is None

    def test_partial_dates_never_borrow_todays_day_of_month(self):
        # THE REGRESSION THIS TASK EXISTS FOR. dateutil's implicit default is
        # datetime.now(), so "March 2025" resolved to 2025-03-15 on the 15th
        # and 2025-03-31 on the 31st. The same frozen fixture parsed
        # differently depending on the calendar day, which would surface in
        # the eval as model variance when the parser was the cause.
        # This test fails on the old implementation on any day but the 1st.
        anchor, precision = parse_date_with_precision("March 2025")
        assert (anchor.day, precision) == (1, "month")

    def test_normalize_date_still_returns_a_bare_date(self):
        assert normalize_date("2026-08-06") == date(2026, 8, 6)
        assert normalize_date("March 2025") == date(2025, 3, 1)
        assert normalize_date("not a date") is None


def test_domain_of():
    assert domain_of("https://www.techcrunch.com/a/b") == "techcrunch.com"
