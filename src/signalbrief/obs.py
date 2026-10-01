from __future__ import annotations

import functools
import os
import threading
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Sequence

from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)

# GenAI semantic conventions (semconv 0.65b0), pinned as literals rather than
# imported. The constants exist only under
# `opentelemetry.semconv._incubating.attributes.gen_ai_attributes`, and an
# underscore-prefixed module is one the library reserves the right to move
# between releases. The attribute *names* are the stable contract every OTLP
# backend reads; the import path is not. Verified against 0.65b0 on
# 2026-07-31 -- if a future version renames these, the fix is one edit here.
GEN_AI_OPERATION_NAME = "gen_ai.operation.name"
GEN_AI_PROVIDER_NAME = "gen_ai.provider.name"
GEN_AI_REQUEST_MODEL = "gen_ai.request.model"
GEN_AI_RESPONSE_MODEL = "gen_ai.response.model"
GEN_AI_USAGE_INPUT_TOKENS = "gen_ai.usage.input_tokens"
GEN_AI_USAGE_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"

SERVICE_NAME = "signalbrief"

_NOOP_TRACER = trace.NoOpTracerProvider().get_tracer(SERVICE_NAME)

_provider: TracerProvider | None = None
_tree: "TreeSpanExporter | None" = None


class TreeSpanExporter(SpanExporter):
    """Buffers finished spans so the run can print one compact tree at the end.

    Nothing can be printed as spans arrive: they finish children-first, so a
    parent's duration is not known until every child is already gone.

    The lock is not decoration. Event extraction, verification, and retrieval
    all run in thread pools, and SimpleSpanProcessor calls export()
    on the thread that ended the span -- so this list is appended to from
    several threads at once. Same reasoning as TokenCounter in llm.py.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.spans: list[ReadableSpan] = []

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        with self._lock:
            self.spans.extend(spans)
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return True


def setup_tracing(*, console_json: bool = False,
                  extra_exporters: list[SpanExporter] | None = None,
                  ) -> TracerProvider:
    """Install a fresh provider. Idempotent by replacement, not by refusal.

    Deliberately does NOT call trace.set_tracer_provider(). That global is
    set-once per process -- a second call logs "Overriding of current
    TracerProvider is not allowed" and silently keeps the first, which makes
    per-test isolation impossible. The usual reason to want the global is so
    third-party instrumentation joins the trace, and this project keeps
    exactly those libraries out of src/ (tests/test_docs.py enforces it), so
    there is nothing to join.
    """
    global _provider, _tree

    _tree = TreeSpanExporter()
    provider = TracerProvider(
        resource=Resource.create({"service.name": SERVICE_NAME})
    )
    provider.add_span_processor(SimpleSpanProcessor(_tree))

    if console_json:
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))

    if os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
        # Imported lazily so the OTLP dependency is only touched when it is
        # actually configured -- and so an unset endpoint costs no import time.
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter,
        )
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))

    for exporter in extra_exporters or []:
        provider.add_span_processor(SimpleSpanProcessor(exporter))

    _provider = provider
    return provider


def shutdown_tracing() -> None:
    """Flush and stop every span processor. Call once, before the process exits.

    The OTLP path uses BatchSpanProcessor, which buffers spans and exports on
    a timer (default up to 5s) or when the buffer fills. A short-lived CLI
    process that exits before that timer fires loses whatever is still
    buffered. SimpleSpanProcessor (the tree and console exporters) already
    exports synchronously, so this is a no-op for them but harmless.

    Safe to call when setup_tracing() was never called -- the CLI calls this
    unconditionally in a finally block, including on paths that exit before
    tracing was ever set up.
    """
    if _provider is not None:
        _provider.shutdown()


def reset_tracing() -> None:
    """Drop the provider. Tests use this; nothing in src/ should."""
    global _provider, _tree
    _provider = None
    _tree = None


def get_tracer() -> trace.Tracer:
    """The tracer, or a no-op one when setup_tracing() was never called."""
    if _provider is None:
        return _NOOP_TRACER
    return _provider.get_tracer(SERVICE_NAME)


def set_attrs(span: trace.Span, **attributes: Any) -> None:
    """Set attributes, skipping None.

    OTel rejects None values with a warning, and half this pipeline's fields
    are legitimately absent -- no lens, no amount, no published date.
    """
    for key, value in attributes.items():
        if value is not None:
            span.set_attribute(key, value)


@contextmanager
def stage_span(name: str, **attributes: Any) -> Iterator[trace.Span]:
    """Open a span with its input attributes; outputs get set on the way out."""
    with get_tracer().start_as_current_span(name) as span:
        set_attrs(span, **attributes)
        yield span


def in_current_context(fn: Callable) -> Callable:
    """Wrap fn so pool workers run under the context active *right now*.

    Capture happens when this is called, so call it on the submitting thread
    inside the span that should be the parent -- not inside the worker.

    Without it, a ThreadPoolExecutor worker starts with an empty context and
    any span it opens becomes a second root: the per-article and per-event
    subtrees disappear from the trace entirely. Verified 2026-07-31 that the
    unwrapped version exports parent=None for every worker span.
    """
    captured = otel_context.get_current()

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        token = otel_context.attach(captured)
        try:
            return fn(*args, **kwargs)
        finally:
            otel_context.detach(token)

    return wrapper


def trace_id_of(span: trace.Span) -> str:
    """32-char lowercase hex trace id, for printing next to the run id."""
    return trace.format_trace_id(span.get_span_context().trace_id)


def _format_duration(nanoseconds: int) -> str:
    seconds = nanoseconds / 1e9
    if seconds < 1:
        return f"{seconds * 1000:.0f}ms"
    if seconds < 60:
        return f"{seconds:.1f}s"
    return f"{int(seconds) // 60}m {int(seconds) % 60:02d}s"


_ATTR_NAMESPACES = ("gen_ai.", "signalbrief.", "tavily.")


def _short_key(key: str) -> str:
    """Strip a known namespace prefix; keep the rest of the key intact.

    Truncating to only the final dot-segment is wrong here: gen_ai.operation.name
    and gen_ai.provider.name both end in "name", and gen_ai.request.model and
    gen_ai.response.model both end in "model" -- collapsing either pair to one
    label silently drops one of the two values from the rendered tree (observed
    on a real run: "name=chat name=nebius" with no way to tell which was which).
    Stripping only the namespace prefix keeps them distinct: "operation.name" vs
    "provider.name", "request.model" vs "response.model".
    """
    for prefix in _ATTR_NAMESPACES:
        if key.startswith(prefix):
            return key[len(prefix):]
    return key


def _format_attrs(attributes: Any, limit: int = 180) -> str:
    """Render attributes as `key=value` pairs, joined and length-capped.

    180, not 90: at 90, a real `chat <model>` span's static, identical-on-
    every-span identity fields (operation.name, provider.name, request.model)
    ate the whole budget before usage.input_tokens / usage.output_tokens ever
    appeared -- making the tracing check ("token attributes are
    populated and non-zero on every chat span") unverifiable in the default
    view, observed on a real run 2026-07-31. Checked against both model names
    this config supports (`moonshotai/Kimi-K2.6`, the longer
    `Qwen/Qwen3-235B-A22B-Instruct-2507`) with realistic 5-digit token counts:
    140 still truncated before output_tokens; 180 reliably shows both.
    """
    if not attributes:
        return ""
    parts = []
    for key, value in attributes.items():
        short_key = _short_key(key)
        text = str(value)
        if len(text) > 40:
            text = text[:37] + "..."
        parts.append(f"{short_key}={text}")
    joined = " ".join(parts)
    return joined if len(joined) <= limit else joined[: limit - 3] + "..."


def render_tree(spans: list[ReadableSpan]) -> str:
    """One indented line per span: name, duration, attributes.

    Attributes are rendered generically rather than from a per-span whitelist.
    A curated table would drift out of sync with the instrumentation the first
    time a stage gains a counter, and nobody would notice.
    """
    if not spans:
        return ""

    children: dict[int | None, list[ReadableSpan]] = {}
    known = {span.context.span_id for span in spans}
    for span in spans:
        parent_id = span.parent.span_id if span.parent else None
        # A span whose parent was not exported is rendered as a root rather
        # than dropped -- losing spans silently is worse than a flat tree.
        if parent_id not in known:
            parent_id = None
        children.setdefault(parent_id, []).append(span)

    for group in children.values():
        group.sort(key=lambda s: s.start_time)

    lines: list[str] = []

    def walk(span: ReadableSpan, depth: int) -> None:
        duration = _format_duration(span.end_time - span.start_time)
        marker = " !" if span.status.status_code.name == "ERROR" else ""
        attrs = _format_attrs(span.attributes)
        label = f"{'  ' * depth}{span.name}{marker}"
        lines.append(f"{label:<44}{duration:>8}  {attrs}".rstrip())
        for child in children.get(span.context.span_id, []):
            walk(child, depth + 1)

    for root in children.get(None, []):
        walk(root, 0)

    return "\n".join(lines)


def trace_summary() -> str:
    """Render everything captured since the last setup_tracing()."""
    if _tree is None:
        return ""
    return render_tree(_tree.spans)
