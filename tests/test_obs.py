from concurrent.futures import ThreadPoolExecutor

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from signalbrief import obs


@pytest.fixture
def exporter():
    """A clean provider per test. reset_tracing() is what makes this safe."""
    memory = InMemorySpanExporter()
    obs.setup_tracing(extra_exporters=[memory])
    yield memory
    obs.reset_tracing()


def test_tracer_is_a_noop_until_setup():
    # The property the whole existing suite depends on: tests that never
    # call setup_tracing() must pay nothing and need no fixture changes.
    obs.reset_tracing()
    with obs.stage_span("free", cost=0) as span:
        assert span.get_span_context().trace_id == 0


def test_stage_span_records_attributes(exporter):
    with obs.stage_span("cluster", records_in=31) as span:
        obs.set_attrs(span, events_out=19, dropped=None)

    (span,) = exporter.get_finished_spans()
    assert span.name == "cluster"
    assert span.attributes["records_in"] == 31
    assert span.attributes["events_out"] == 19
    # None is dropped rather than exported: OTel rejects None attribute values
    # with a warning, and half the pipeline's counters are legitimately absent
    # (no lens, no amount, no published date).
    assert "dropped" not in span.attributes


def test_in_current_context_reparents_pool_workers(exporter):
    # The bug this exists to catch: ThreadPoolExecutor workers start with an
    # empty OTel context, so a span opened inside one becomes a SECOND ROOT
    # and the entire subtree vanishes from the trace. Verified 2026-07-31
    # that the unwrapped version exports parent=None for all three workers.
    def work(i):
        with obs.stage_span("child", i=i):
            pass

    with obs.stage_span("parent") as parent:
        parent_id = parent.get_span_context().span_id
        wrapped = obs.in_current_context(work)
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(wrapped, range(3)))

    spans = exporter.get_finished_spans()
    children = [s for s in spans if s.name == "child"]
    assert len(children) == 3
    assert [s.parent.span_id for s in children] == [parent_id] * 3


def test_render_tree_nests_children_under_parents(exporter):
    with obs.stage_span("signalbrief.run"):
        with obs.stage_span("retrieve"):
            with obs.stage_span("tavily.search", query="anthropic funding"):
                pass
        with obs.stage_span("cluster", events_out=19):
            pass

    tree = obs.render_tree(exporter.get_finished_spans())
    lines = [line for line in tree.splitlines() if line.strip()]

    assert lines[0].startswith("signalbrief.run")
    # Children are indented under their parent and ordered by start time,
    # not by completion order -- retrieve finishes after its own child.
    assert lines[1].lstrip().startswith("retrieve")
    assert lines[2].lstrip().startswith("tavily.search")
    assert lines[3].lstrip().startswith("cluster")
    assert len(lines[2]) - len(lines[2].lstrip()) > len(lines[1]) - len(lines[1].lstrip())
    assert "events_out=19" in lines[3]


def test_render_tree_of_nothing_is_empty():
    assert obs.render_tree([]) == ""


def test_chat_span_shows_both_token_counts_before_truncating(exporter):
    # Regression: fixing the name/model key collision made the (correct,
    # necessary) attribute keys longer -- operation.name, provider.name,
    # request.model are static and identical on every chat span in the
    # codebase, yet at the old 90-char limit they ate the whole budget
    # before usage.input_tokens/usage.output_tokens ever appeared. That made
    # the tracing check ("token attributes are populated and
    # non-zero on every chat span") unverifiable in the default tree view.
    # Observed directly on a real run, 2026-07-31.
    with obs.stage_span(
        "chat moonshotai/Kimi-K2.6",
        **{
            obs.GEN_AI_OPERATION_NAME: "chat",
            obs.GEN_AI_PROVIDER_NAME: "nebius",
            obs.GEN_AI_REQUEST_MODEL: "moonshotai/Kimi-K2.6",
            "signalbrief.schema": "ExtractedEvents",
            "signalbrief.attempts": 1,
        },
    ) as span:
        obs.set_attrs(span, **{
            obs.GEN_AI_USAGE_INPUT_TOKENS: 21044,
            obs.GEN_AI_USAGE_OUTPUT_TOKENS: 1904,
            obs.GEN_AI_RESPONSE_MODEL: "moonshotai/Kimi-K2.6",
        })

    (line,) = obs.render_tree(exporter.get_finished_spans()).splitlines()
    assert "usage.input_tokens=21044" in line
    assert "usage.output_tokens=1904" in line


def test_render_tree_does_not_collide_genai_attribute_names(exporter):
    # Regression: shortening every key to only its final dot-segment mapped
    # gen_ai.operation.name AND gen_ai.provider.name to "name", and
    # gen_ai.request.model AND gen_ai.response.model to "model" -- silently
    # dropping one of each pair from the rendered line. Observed on a real
    # run as "name=chat name=nebius ... model=moonshotai/Kimi-K2.6" with no
    # way to tell which value belonged to which attribute.
    with obs.stage_span(
        "chat m",
        **{
            obs.GEN_AI_OPERATION_NAME: "chat",
            obs.GEN_AI_PROVIDER_NAME: "nebius",
            obs.GEN_AI_REQUEST_MODEL: "m1",
        },
    ) as span:
        obs.set_attrs(span, **{obs.GEN_AI_RESPONSE_MODEL: "m2"})

    (line,) = obs.render_tree(exporter.get_finished_spans()).splitlines()
    assert "operation.name=chat" in line
    assert "provider.name=nebius" in line
    assert "request.model=m1" in line
    assert "response.model=m2" in line


def test_trace_id_is_32_char_hex(exporter):
    with obs.stage_span("signalbrief.run") as span:
        trace_id = obs.trace_id_of(span)
    assert len(trace_id) == 32
    assert int(trace_id, 16) > 0


def test_shutdown_flushes_a_batch_processor():
    # The real risk this guards against: OTLP export uses BatchSpanProcessor,
    # which buffers spans and exports on a timer (default up to 5s) or when
    # the buffer fills. A short-lived CLI process that exits before that
    # timer fires loses whatever is still buffered. shutdown() forces one
    # final flush before tearing every processor down.
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    obs.setup_tracing()
    memory = InMemorySpanExporter()
    obs._provider.add_span_processor(BatchSpanProcessor(memory))

    with obs.stage_span("x"):
        pass
    assert len(memory.get_finished_spans()) == 0, "should still be buffered"

    obs.shutdown_tracing()

    assert len(memory.get_finished_spans()) == 1
    obs.reset_tracing()


def test_shutdown_before_setup_does_not_raise():
    obs.reset_tracing()
    obs.shutdown_tracing()  # must be a no-op, not a crash
