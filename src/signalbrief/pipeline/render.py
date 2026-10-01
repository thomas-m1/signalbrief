from __future__ import annotations

from signalbrief.models import Brief, Event
from signalbrief.pipeline.evidence import EvidenceStore


def _citations(event: Event, store: EvidenceStore) -> list[str]:
    lines = []
    for evidence_id in event.evidence_ids:
        evidence = store.get(evidence_id)
        if evidence is None:
            continue
        source = evidence.source
        lines.append(f"  - [{evidence_id}] {source.title} — {source.url}")
    return lines


def _render_event(event: Event, store: EvidenceStore) -> str:
    # The raw status word, not a friendlier synonym: "supported" is the value
    # the eval scores and the docs use, and translating it in the rendered
    # output would make the brief and the metrics table disagree.
    status = event.verification.status if event.verification else "unverified"

    parts = [f"### {event.headline}", ""]

    facts = [f"**{event.entity}** · {event.event_type}"]
    if event.amount:
        facts.append(f"amount {event.amount}")
    if event.announcement_date:
        # This is the field novelty actually keys on -- shown so a reader can
        # eyeball a suspected repeat against a prior run's brief without
        # cross-referencing the state file by hand. Live run, 2026-07-31: a
        # duplicate slipped through as "new" and this field being invisible
        # was part of why it wasn't caught by reading the brief alone.
        precision = (f" ({event.announcement_precision})"
                    if event.announcement_precision else "")
        facts.append(f"announced {event.announcement_date.isoformat()}{precision}")
    if event.event_date:
        precision = f" ({event.date_precision})" if event.date_precision else ""
        facts.append(f"event date {event.event_date.isoformat()}{precision}")
    if event.event_status != "completed":
        facts.append(f"status {event.event_status}")
    facts.append(f"materiality {event.materiality:.2f}")
    facts.append(f"verification: {status}")
    parts.append(" · ".join(facts))
    parts.append("")

    for record in event.records:
        if record.evidence_quote:
            parts.append(f"> {record.evidence_quote} [{record.evidence_id}]")
            parts.append("")

    if event.verification and event.verification.checks:
        # Individual checks, not just the aggregate status: "partial" alone
        # doesn't say which check failed or why, and CheckResult.detail
        # already carries that -- it was just never rendered.
        for check in event.verification.checks:
            mark = "passed" if check.passed else "failed"
            parts.append(f"- check ({check.kind}, {mark}): {check.detail}")
        parts.append("")

    citations = _citations(event, store)
    if citations:
        parts.append("Sources:")
        parts.extend(citations)
        parts.append("")
    return "\n".join(parts)


def render_brief(brief: Brief, store: EvidenceStore) -> str:
    """Markdown brief: events, citations, metrics, and what was skipped.

    Verification status is rendered on every event rather than filtered on:
    an unsupported claim the reader can see is honest, an unsupported claim
    silently dropped is a decision made on their behalf.
    """
    generated = brief.generated_at.date().isoformat()
    out = [
        f"# signalbrief — {brief.config_name}",
        "",
        f"Window: {brief.window} · Generated: {generated} · Run: {brief.run_id}",
    ]
    if brief.trace_id:
        # Shown only when set: with no OTLP backend configured, a trace_id
        # points at nothing retrievable anywhere, and printing a dead field
        # in the persisted brief would be clutter for the common case.
        out.append(f"Trace: {brief.trace_id}")
    out.append("")

    out.append("## New")
    out.append("")
    if brief.new_events:
        out.extend(_render_event(e, store) for e in brief.new_events)
    else:
        out.extend(["No new events this window.", ""])

    if brief.updated_events:
        out.extend(["## Updated", ""])
        out.extend(_render_event(e, store) for e in brief.updated_events)

    m = brief.metrics
    out.extend([
        "## Run metrics",
        "",
        f"- Articles retrieved: {m.articles_retrieved} "
        f"(after dedup {m.articles_after_dedup}, extracted {m.articles_extracted})",
        f"- Events: {m.events_before_cluster} extracted → "
        f"{m.events_after_cluster} clustered → {m.events_new} new",
        f"- Filtered: {m.events_background} background, "
        f"{m.events_out_of_window} out of window, "
        f"{m.events_below_floor} below materiality floor",
        f"- Already reported (suppressed): {brief.suppressed_count}",
        f"- Claim support rate: {m.support_rate:.0%}",
        f"- Tokens: {m.input_tokens} in / {m.output_tokens} out · "
        f"{m.latency_ms} ms",
        "",
    ])

    if brief.degraded:
        out.extend(["## Degraded", "",
                    "These units of work failed and were skipped; "
                    "everything else still shipped.", ""])
        for degradation in brief.degraded:
            out.append(f"- **{degradation.stage}** · {degradation.subject} — "
                       f"{degradation.reason}")
        out.append("")

    return "\n".join(out)
