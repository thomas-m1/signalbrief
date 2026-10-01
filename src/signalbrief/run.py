from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone

from pydantic import BaseModel

from signalbrief import obs
from signalbrief.config import Config
from signalbrief.llm import LLM
from signalbrief.models import Brief, Degradation, RunMetrics
from signalbrief.pipeline.cluster import cluster_events, filter_by_materiality
from signalbrief.pipeline.evidence import EvidenceStore, dedup_sources
from signalbrief.pipeline.events import extract_events, filter_by_recency
from signalbrief.pipeline.extract import extract_content
from signalbrief.pipeline.novelty import classify_novelty
from signalbrief.pipeline.plan import plan_queries
from signalbrief.pipeline.retrieve import retrieve
from signalbrief.pipeline.verify import verify_events
from signalbrief.state import StateStore
from signalbrief.tavily import SearchClient


class StageFlags(BaseModel):
    """Which optional stages run.

    Exists for the eval harness's baseline arm: a naive tracker with dedup,
    the materiality filter, verification, and novelty off, scored on the
    same fixtures and labels. A flag rather than a fork, so the
    baseline exercises the same code path the real run does.
    """

    dedup: bool = True
    materiality_filter: bool = True
    verify: bool = True
    novelty: bool = True


def run_once(config: Config, client: SearchClient, llm: LLM,
             state_store: StateStore, now: datetime | None = None,
             frozen_queries: list[str] | None = None,
             stages: StageFlags | None = None,
             run_id: str | None = None) -> tuple[Brief, EvidenceStore]:
    """Run the whole pipeline once and return the brief plus its evidence.

    Constructs nothing: every collaborator arrives as an argument,
    so the CLI wires live clients, the eval harness wires fixtures, and a
    future scheduler calls this directly with no refactor.

    run_id is a parameter rather than a local so one id can be shared with
    the Tavily client's X-Session-Id header before the run starts. That makes
    the trace, the brief, and Tavily's own usage logs joinable on one key --
    which is the point of the correlation described in docs/architecture.md.

    The evidence store is returned alongside the brief because rendering needs
    it for citations, and because the eval harness inspects it directly.
    """
    stages = stages or StageFlags()
    now = now or datetime.now(timezone.utc)
    today = now.date()
    started = time.monotonic()
    run_id = run_id or uuid.uuid4().hex[:12]

    with obs.stage_span(
        "signalbrief.run",
        **{
            "signalbrief.run_id": run_id,
            "signalbrief.config": config.name,
            "signalbrief.watchlist_size": len(config.watchlist),
            "signalbrief.window": config.window,
            "signalbrief.lens_set": config.has_lens,
        },
    ) as root:
        degraded: list[Degradation] = []
        metrics = RunMetrics()

        # 1 — plan
        with obs.stage_span("plan", frozen=frozen_queries is not None) as span:
            queries = plan_queries(config, llm, frozen=frozen_queries)
            obs.set_attrs(span, queries_out=len(queries))

        # 2 — retrieve
        with obs.stage_span("retrieve", queries_in=len(queries)) as span:
            sources, retrieve_degraded = retrieve(
                queries, config, client, max_concurrency=config.max_concurrency)
            degraded.extend(retrieve_degraded)
            metrics.articles_retrieved = len(sources)
            obs.set_attrs(span, sources_out=len(sources),
                          failures=len(retrieve_degraded))

        # 3 — evidence store + dedup
        with obs.stage_span("dedup", sources_in=len(sources),
                            enabled=stages.dedup) as span:
            kept_sources = dedup_sources(sources) if stages.dedup else sources
            metrics.articles_after_dedup = len(kept_sources)
            store = EvidenceStore(now=now)
            store.add_sources(kept_sources)
            obs.set_attrs(span, sources_out=len(kept_sources),
                          dropped=len(sources) - len(kept_sources))

        # 4 — extract full text for the top-ranked articles
        with obs.stage_span("extract", top_k=config.extract_top_k) as span:
            degraded.extend(
                extract_content(store, client, config.extract_top_k, today))
            metrics.articles_extracted = sum(1 for e in store.items if e.text)
            obs.set_attrs(span, articles_extracted=metrics.articles_extracted)

        # 5 — per-article event extraction
        with obs.stage_span(
            "event_extract",
            articles_in=sum(1 for e in store.items if e.text),
        ) as span:
            records, truncated = extract_events(
                store, llm, config, degraded, today,
                max_concurrency=config.max_concurrency)
            metrics.events_before_cluster = len(records)
            metrics.articles_truncated = truncated
            obs.set_attrs(span, records_out=len(records), truncated=truncated)

        # 5b — recency filter (on announcement_date, not event_date)
        with obs.stage_span("recency", records_in=len(records)) as span:
            records, recency = filter_by_recency(records, config.window, today)
            metrics.events_background = recency.background
            metrics.events_out_of_window = recency.out_of_window
            obs.set_attrs(span, records_out=len(records),
                          background=recency.background,
                          out_of_window=recency.out_of_window)

        # 6 — cluster, then filter by materiality
        with obs.stage_span("cluster", records_in=len(records)) as span:
            events = cluster_events(records)
            metrics.events_after_cluster = len(events)
            if stages.materiality_filter:
                events, below_floor = filter_by_materiality(
                    events, config.materiality_floor)
                metrics.events_below_floor = below_floor
            obs.set_attrs(
                span,
                events_out=metrics.events_after_cluster,
                below_floor=metrics.events_below_floor,
                # Measured BEFORE the materiality filter. Using the filtered
                # count would fold "we dropped low-value events" into "we
                # collapsed multi-outlet coverage" and report a flattering
                # compression ratio for the wrong reason -- the eval scores
                # clustering, not filtering.
                compression_ratio=round(
                    metrics.events_after_cluster / len(records), 3
                ) if records else 0.0,
            )

        # 7 — verify
        with obs.stage_span("verify", claims_checked=len(events),
                            enabled=stages.verify) as span:
            if stages.verify:
                verify_events(events, store, llm, degraded,
                              max_concurrency=config.max_concurrency)
                verifications = [e.verification for e in events
                                 if e.verification]
                rates = [v.support_rate for v in verifications]
                metrics.support_rate = sum(rates) / len(rates) if rates else 0.0
                # mechanical_pass and judged_pass are split because they are
                # different measurements: the first is
                # a string match with no token cost, the second is an LLM
                # judgment. One combined number would hide which tier is
                # doing the work.
                checks = [c for v in verifications for c in v.checks]
                obs.set_attrs(
                    span,
                    support_rate=metrics.support_rate,
                    mechanical_pass=sum(1 for c in checks
                                        if c.kind != "prose" and c.passed),
                    mechanical_total=sum(1 for c in checks
                                         if c.kind != "prose"),
                    judged_pass=sum(1 for c in checks
                                    if c.kind == "prose" and c.passed),
                    judged_total=sum(1 for c in checks if c.kind == "prose"),
                    supported=sum(1 for v in verifications
                                  if v.status == "supported"),
                    partial=sum(1 for v in verifications
                                if v.status == "partial"),
                )

        # 8 — novelty
        with obs.stage_span("novelty", events_in=len(events),
                            enabled=stages.novelty) as span:
            if stages.novelty:
                classify_novelty(events, state_store, now)
            else:
                for event in events:
                    event.status = "new"
                    event.first_seen = now

            new_events = [e for e in events if e.status == "new"]
            updated_events = [e for e in events if e.status == "updated"]
            suppressed = [e for e in events if e.status == "already_reported"]
            obs.set_attrs(span, novel=len(new_events),
                          updated=len(updated_events),
                          suppressed=len(suppressed))

        metrics.events_new = len(new_events)
        metrics.events_suppressed = len(suppressed)
        metrics.input_tokens = llm.counter.input_tokens if hasattr(llm, "counter") else 0
        metrics.output_tokens = llm.counter.output_tokens if hasattr(llm, "counter") else 0
        metrics.latency_ms = int((time.monotonic() - started) * 1000)

        trace_id = obs.trace_id_of(root)
        if trace_id == "0" * 32:
            # A no-op span's trace id is 32 zeros. Storing that would be a
            # fabricated id that looks real in the brief and resolves to
            # nothing in any backend.
            trace_id = None

        brief = Brief(
            config_name=config.name,
            run_id=run_id,
            trace_id=trace_id,
            window=config.window,
            generated_at=now,
            new_events=new_events,
            updated_events=updated_events,
            suppressed_count=len(suppressed),
            metrics=metrics,
            degraded=degraded,
        )
        obs.set_attrs(root, **{
            "signalbrief.input_tokens": metrics.input_tokens,
            "signalbrief.output_tokens": metrics.output_tokens,
        })
        return brief, store
