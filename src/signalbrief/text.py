from __future__ import annotations

import re
from datetime import date, datetime
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from dateutil import parser as dateparser

# Exact names, not prefixes: "ref" is a tracking param but "reference" may
# be part of a URL's identity, and wrongly stripping it would merge two
# genuinely different articles during dedup.
_TRACKING_EXACT = {
    "fbclid", "gclid", "msclkid", "mc_cid", "mc_eid", "igshid",
    "ref", "ref_src", "referrer",
}
_TRACKING_PREFIXES = ("utm_",)


def _is_tracking_param(key: str) -> bool:
    lowered = key.lower()
    return lowered in _TRACKING_EXACT or lowered.startswith(_TRACKING_PREFIXES)


def canonicalize_url(url: str) -> str:
    """Reduce a URL to a stable identity key.

    Strips tracking params, fragments, trailing slash, "www.", and host case,
    and sorts remaining params so two orderings of the same query match.
    Path case is preserved: paths are case-sensitive, hosts are not.
    """
    parsed = urlparse(url.strip())
    query = sorted(
        (k, v) for k, v in parse_qsl(parsed.query) if not _is_tracking_param(k)
    )
    netloc = parsed.netloc.lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]
    path = parsed.path.rstrip("/")
    return urlunparse((parsed.scheme.lower(), netloc, path, "", urlencode(query), ""))


def domain_of(url: str) -> str:
    netloc = urlparse(url).netloc.lower()
    return netloc[4:] if netloc.startswith("www.") else netloc


def shingles(text: str, n: int = 5) -> set[str]:
    """Overlapping n-grams of alphanumeric tokens, for similarity comparison."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if not tokens:
        return set()
    if len(tokens) < n:
        return {" ".join(tokens)}
    return {" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def title_similarity(a: str, b: str) -> float:
    """Headline similarity via word-level (unigram) overlap.

    Bigrams were tried first and rejected: outlets reorder clauses heavily
    when covering the same event ("raises $2B in Series F" vs "closes $2B
    Series F round" share only the bigram "series f"), so n=2 undercounts
    obvious matches. Unigram overlap is robust to reordering. This is always
    called after entity and event_type already match (cluster_events,
    classify_novelty), so cross-entity confusion between two differently
    templated headlines is not a practical risk.
    """
    return jaccard(shingles(a, n=1), shingles(b, n=1))


_MULTIPLIERS = {
    "k": 1_000, "thousand": 1_000,
    "m": 1_000_000, "mm": 1_000_000, "million": 1_000_000,
    "b": 1_000_000_000, "bn": 1_000_000_000, "billion": 1_000_000_000,
    "t": 1_000_000_000_000, "trillion": 1_000_000_000_000,
}

_AMOUNT_RE = re.compile(
    r"\$\s*(\d[\d,]*\.?\d*)\s*(k|mm|m|bn|b|t|thousand|million|billion|trillion)?\b"
    r"|(\d[\d,]*\.?\d*)\s*(k|mm|m|bn|b|t|thousand|million|billion|trillion)\b",
    re.IGNORECASE,
)


def _parse_amount_match(match: re.Match) -> int | None:
    """Read one regex match into whole currency units.

    The pattern has two alternatives: currency-marked ($200, $200M) and
    magnitude-worded (200 million). One of them must have matched, which is
    what keeps a bare year like "2026" from reading as an amount.
    """
    digits = match.group(1) or match.group(3)
    suffix = match.group(2) or match.group(4)
    if digits is None:
        return None
    try:
        value = float(digits.replace(",", ""))
    except ValueError:
        return None
    if suffix:
        value *= _MULTIPLIERS[suffix.lower()]
    return int(value)


def normalize_amount(text: str) -> int | None:
    """Return a currency amount in whole units, or None if there isn't one.

    Requires a currency marker or a magnitude word, so bare integers such as
    years are never misread as amounts.
    """
    match = _AMOUNT_RE.search(text)
    return _parse_amount_match(match) if match else None


def find_amounts(text: str) -> set[int]:
    """Every currency amount stated in a body of text."""
    found: set[int] = set()
    for match in _AMOUNT_RE.finditer(text):
        amount = _parse_amount_match(match)
        if amount is not None:
            found.add(amount)
    return found


_DATE_CANDIDATE_RE = re.compile(
    r"\b(\d{4}-\d{2}-\d{2}"
    r"|\d{1,2}\s+[A-Za-z]{3,9},?\s+\d{4}"
    r"|[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4})\b"
)


# Two probes differing in every component. A component that comes back equal
# from both parses was present in the string; one that differs was filled from
# the default. This replaces dateutil's implicit datetime.now() default, which
# made parsing depend on the wall clock.
_PROBE_A = datetime(2000, 1, 1)
_PROBE_B = datetime(2001, 6, 15)


def parse_date_with_precision(text: str | None) -> tuple[date, str] | None:
    """Parse a date and report how much of it the string actually stated.

    Returns (anchor, precision) where the anchor is the START of the stated
    period -- "March 2025" is (2025-03-01, "month") -- so the anchor is never
    a value the text did not support. Returns None when no year is stated,
    because an event with no year cannot be placed in a window or a novelty
    bucket, and guessing one would be worse than dropping it.

    Precision is derived from the string rather than trusted from the model:
    the string is what the model actually wrote, and it cannot disagree with
    itself.
    """
    if not text:
        return None
    try:
        a = dateparser.parse(text, default=_PROBE_A, fuzzy=False)
        b = dateparser.parse(text, default=_PROBE_B, fuzzy=False)
    except (ValueError, OverflowError, TypeError):
        return None
    if a is None or b is None or a.year != b.year:
        return None
    if a.month != b.month:
        return date(a.year, 1, 1), "year"
    if a.day != b.day:
        return date(a.year, a.month, 1), "month"
    return date(a.year, a.month, a.day), "day"


def normalize_date(text: str | None) -> date | None:
    """The anchor from parse_date_with_precision, for callers that only want a date."""
    parsed = parse_date_with_precision(text)
    return parsed[0] if parsed else None


def find_dates(text: str) -> set[date]:
    """Every parseable date stated in a body of text."""
    found: set[date] = set()
    for candidate in _DATE_CANDIDATE_RE.findall(text):
        parsed = normalize_date(candidate)
        if parsed is not None:
            found.add(parsed)
    return found
