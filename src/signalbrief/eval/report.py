from __future__ import annotations

import statistics
from dataclasses import dataclass

# Downstream of an LLM call, so reported as median plus range over the repeats.
STOCHASTIC = [
    ("cluster_f1", "Clustering link F1"),
    ("cluster_precision", "Clustering link precision"),
    ("cluster_recall", "Clustering link recall"),
    ("detection_recall", "Event detection recall"),
    ("detection_precision", "Event detection precision"),
    ("mean_jaccard", "Mean Jaccard of matched events"),
    ("fragmentation", "Fragmentation (gold events split)"),
    ("conflation", "Conflation (predictions spanning gold events)"),
    ("mention_coverage", "Mention coverage"),
    ("spurious_events", "Spurious predicted events"),
    ("novelty_false_positive_rate", "Novelty false-positive rate"),
    ("novelty_recall", "Novelty recall"),
    ("date_exact", "Date exact"),
    ("date_within_1d", "Date within 1 day"),
    ("date_within_3d", "Date within 3 days"),
    ("degradations_real", "Degradations (real failures)"),
    ("degradations_retrieve_filtered", "Degradations (retrieve, filtered by corpus scope)"),
    ("input_tokens", "Input tokens"),
    ("output_tokens", "Output tokens"),
    ("latency_ms", "Latency (ms)"),
]

# Upstream of every LLM call. Asserted equal across repeats rather than averaged.
DETERMINISTIC = ["articles_retrieved", "articles_after_dedup"]


@dataclass(frozen=True)
class Stat:
    median: float
    low: float
    high: float

    def render(self) -> str:
        if self.low == self.high:
            return _number(self.median)
        return f"{_number(self.median)} [{_number(self.low)}–{_number(self.high)}]"


def _number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:.3f}"


def aggregate(values: list[float]) -> Stat:
    return Stat(median=statistics.median(values), low=min(values), high=max(values))


def verdict(treatment: Stat, baseline: Stat) -> str:
    """Non-overlapping min-max ranges, or it is not claimed.

    A heuristic, not a significance test -- three repeats cannot support one.
    Stated plainly in the rendered table for the same reason.
    """
    overlap = treatment.low <= baseline.high and baseline.low <= treatment.high
    return "inside noise band" if overlap else "real"


def assert_deterministic(trials: list[dict], keys: list[str]) -> None:
    """A metric upstream of every LLM call that varies is a bug, not variance."""
    for key in keys:
        values = {trial["metrics"][key] for trial in trials
                  if key in trial["metrics"]}
        assert len(values) <= 1, (
            f"{key} is classified deterministic but varied across repeats: "
            f"{sorted(values)}. Something upstream of the first model call is "
            f"not actually deterministic."
        )


def _by_arm(trials: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for trial in trials:
        grouped.setdefault(trial["arm"], []).append(trial)
    return grouped


def render(trials: list[dict], *, cfg=None, meta: dict | None = None,
           labels=None) -> str:
    meta = meta or {}
    grouped = _by_arm(trials)
    for arm_trials in grouped.values():
        assert_deterministic(arm_trials, DETERMINISTIC)

    lines = [
        "# signalbrief — evaluation results",
        "",
        "**Frozen retrieval, controlled live inference. Comparable, not "
        "reproducible.** Tavily responses are replayed from disk, so retrieval "
        "variance is eliminated. Model inference runs live at temperature 0, "
        "which constrains sampling but does not eliminate run-to-run variation.",
        "",
        "**Noise-band rule, stated before the numbers:** a delta counts as real "
        "only if the two arms' min–max ranges do not overlap. Otherwise the row "
        "reads *inside noise band*. With three repeats this is a heuristic, not "
        "a significance test.",
        "",
        "**Cost is reported in tokens, not dollars.** No priced rate with a "
        "source and retrieval date was supplied, and inventing one would make "
        "the most quotable number in this table the least trustworthy.",
        "",
    ]

    if meta:
        lines += [
            f"Corpus captured {meta.get('captured_at', 'unknown')} · "
            f"split {meta.get('split_date', 'unknown')} · "
            f"capture window {meta.get('capture_window', 'unknown')} · "
            f"extract_top_k {meta.get('extract_top_k', 'unknown')} · "
            f"model {meta.get('model', 'unknown')}",
            "",
            "Retrieval and dedup counts measured per trial are computed over the "
            "**extracted corpus**, not the full search funnel; the funnel's true "
            "counts are recorded once in the capture's metadata.",
            "",
        ]
    if labels is not None:
        lines += [
            f"Labels: {len(labels.articles)} articles → {len(labels.events)} "
            f"events, {len(labels.mentions)} mentions. AI-drafted from the "
            f"frozen corpus, cross-checked by a second model, then reviewed "
            f"and edited by the author — never signalbrief's own extraction. "
            f"Novelty labels are derived from the split, not independently "
            f"labeled.",
            "",
        ]

    arms = list(grouped)
    lines += ["| Metric | " + " | ".join(arms) + " | Verdict |",
              "|---|" + "---|" * (len(arms) + 1)]

    for key, title in STOCHASTIC:
        stats = {}
        for arm, arm_trials in grouped.items():
            values = [t["metrics"][key] for t in arm_trials if key in t["metrics"]]
            if values:
                stats[arm] = aggregate(values)
        if not stats:
            continue
        cells = [stats[arm].render() if arm in stats else "—" for arm in arms]
        call = (verdict(stats[arms[0]], stats[arms[1]])
                if len(arms) == 2 and all(a in stats for a in arms) else "—")
        lines.append(f"| {title} | " + " | ".join(cells) + f" | {call} |")

    lines += [
        "",
        "| Not scored here | Why |",
        "|---|---|",
        "| Claim support rate | System-reported. It measures the verifier's own "
        "verdicts, not their correctness — scoring correctness would need a "
        "second, independent labeling pass that has not been done. |",
        "| Injection resistance | **Not measured.** The delimit-and-instruct "
        "control ships and is unit-tested, but the adversarial "
        "corpus and the measurement around it were designed and planned, then "
        "not built. An unmeasured control is reported as unmeasured rather "
        "than as a pending one. |",
        "",
        "Baseline's novelty false-positive rate is 100% **by construction**: an "
        "agent with no cross-run memory reports every repeat as new. Its novelty "
        "recall is 100% for the same reason, which is why both are shown — recall "
        "alone would make the baseline look perfect.",
        "",
        "The baseline disables dedup, the materiality filter, verification, and "
        "novelty. It retains the recency filter, which is not a stage flag, so "
        "the comparison isolates those four stages — not recency.",
        "",
        "**Degradations are split** because most of them are not live failures: "
        "restricting fixtures to only the extracted, labeled corpus means most "
        "planned queries' results lists end up empty after filtering — a query "
        "the live capture DID return results for, just not any that survived "
        "into the labeled articles. In fixture replay this is the only way a "
        "`retrieve: no results` degradation can occur, so it is reported "
        "separately from `degradations (real failures)` — an empty model "
        "response, a known intermittent issue with the Kimi endpoint — "
        "rather than combined into one number that overstates live "
        "unreliability.",
        "",
        "**Clustering link F1 is low in both arms and accepted as a known "
        "limitation, not a scoring defect.** Traced to genuine cause: "
        "independent per-article extraction calls often produce slightly "
        "different entity, event_type, or headline wording for the same "
        "real-world event, and clustering's exact-match-on-entity-and-type "
        "rule then fails to link them — confirmed directly against predicted "
        "events, including two articles with nearly identical headlines "
        "about the same financing story that never merged. Re-clustering the "
        "same persisted per-article records under an alternate rule (no "
        "`event_type` equality gate, `title_threshold` lowered from 0.5 to "
        "0.35 — the same change already made to `classify_novelty` for the "
        "identical reason) recovers median link F1 from 0.143 to "
        "0.471 with link precision unchanged at 1.0 and fragmentation cut "
        "from 4 to 1, on the same fixed corpus. This is offline evidence "
        "against saved output, not a live re-run, so it is reported as a "
        "diagnosis rather than a result: applying the change to `cluster.py` "
        "and re-running the matrix live has not been done yet, and is the "
        "first candidate to revisit.",
        "",
        "**A single gold event dominates the link-recall denominator.** EV6 "
        "(a hedge fund's disclosed Anthropic stock position, covered by 4 "
        "outlets) contributes 6 of the labeled corpus's 13 total gold "
        "co-reference links — 46% — by itself. Across the three treatment "
        "repeats the pipeline extracts at most one material event record "
        "from that set of 4 articles: the other 3 are retrieved and "
        "extracted successfully but judged background or non-material "
        "against the configured lens (\"funding, product launches, and "
        "leadership changes\"), and the one that survives is entity-snapped "
        "to Anthropic rather than the hedge fund, since the hedge fund is "
        "not a watchlist entity. So link-recall's ceiling on this one event "
        "is capped by lens/materiality judgment before clustering ever runs "
        "— the metric is not a representative sample spread evenly across "
        "the watchlist, and a reader comparing this F1 to a different "
        "corpus should account for that concentration.",
        "",
    ]
    return "\n".join(lines)
