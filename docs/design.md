# Design notes

Why signalbrief is built the way it is, what the measurements say, and where
it falls short. The component-level view is
[`architecture.md`](architecture.md), and how the evaluation works is in
[`evals/README.md`](../evals/README.md).

## Why a tracker

A one-shot research agent — question in, answer out — has a subjective quality
bar: was that a good answer? A tracker that runs the same watchlist every week
has problems that can be scored objectively against hand-checked labels:

1. **Syndication dominates.** One funding announcement gets covered by thirty
   outlets. A naive tracker reports it thirty times.
2. **Memory is the product.** The value is not "what happened" but "what
   happened that you haven't already been told."
3. **Trust breaks in specific ways.** A tracker that repeats itself gets
   ignored; one that states something its source didn't say is worse than
   none.

Each maps to a metric — clustering F1, novelty false-positive rate, claim
support. Two of the three are scored against labels today; claim support is
not (see [Known limits](#known-limits)).

## A deterministic pipeline, not an agent loop

A tracker's control flow is never in question: it always plans queries,
searches, extracts, and verifies. Letting a model choose that sequence buys
nothing and costs per-stage evaluation and comparable traces.

`run_once` runs nine explicit stages — `plan → retrieve → dedup → extract →
event-extract → recency → cluster → verify → novelty` — and the CLI renders
the result. Each stage is a named OpenTelemetry span, so the trace tree and
the code read the same. LLM calls are confined to the three stages that need
judgment: query planning, event extraction (which also scores materiality),
and claim verification. Dedup, recency, clustering, the materiality filter,
and the mechanical claim checks are ordinary deterministic code.

## The evidence store

Retrieved article text goes into an evidence store and is never passed to a
model wholesale. Event extraction reads one article per call, so prompt size
is independent of corpus size: the ecosystem eval capture's funnel of 172
retrieved results, 143 after dedup and 20 extracted (recorded in the capture's
metadata; the capture itself is not in this repository, see
[`evals/README.md`](../evals/README.md)) costs the same
per-call context as extracting one. That makes `extract_top_k` a cost decision
rather than a context-window constraint.

## Four dates, never silently substituted

The first end-to-end run reported "Anthropic raises $3.5B in March 2025" as
this week's news with `window: week`. There were two independent causes:
Tavily's `time_range` filters on *publish* date, so a recap article drags old
events in with it; and the pipeline had no representation of when an event
actually happened.

The fix separates `retrieved_at`, `published_date`, `announcement_date`, and
`event_date`. Dates read from article text carry an explicit precision — `day`, `month`, or
`year` — derived from the shape of the date string, never from the model's
claim or the wall clock. When an article states no date, the publish date is
used and marked `inferred`, which lets verification skip it instead of
grading the pipeline's own backfill. Recency filters on announcement date,
because the question is "did this become news this week": a launch announced
today for 2027 is kept, with its future date intact.

## Verification that fails closed

Two tiers: normalized
string matching for amounts and dates ("$2B" matches "2 billion"), then an
LLM judge for prose claims. Every default points at *unsupported* — an
unparseable amount fails, and an event with no applicable checks is
`unsupported`, not vacuously `supported`.

Verification does not defend against prompt injection: an injected claim is
present in the source text by construction, so a "does this figure appear"
check passes it. That needs its own control. Untrusted content is wrapped in
an `<article>` envelope with delimiter neutralization. The control ships and
is unit-tested; its effectiveness against a live model is not measured.

## Model and concurrency

The default model is Kimi K2.6 on Nebius Token Factory; `model:` in a config
overrides it. Three things about that choice were measured rather than
assumed:

- **Plain JSON, not tool calling.** On this host, `with_structured_output()`
  failed deterministically for some entity names in the prompt — 0 of 5 for
  "LangChain", "Anthropic", and even "Microsoft". Asking for plain JSON and
  validating it against the Pydantic schema fixed every failing case (20 of
  20). No retry would have: a deterministic failure fails every time.
- **Concurrency, not fewer calls.** Timing each stage of a 13-minute run
  showed event extraction at about 90% of it, as independent, I/O-bound
  calls. Retrieval and extraction now run with bounded concurrency (default
  5, results reassembled in input order so output stays deterministic),
  which took the same run from about 13 minutes to 2.2.
- **Model quality is not settled.** Kimi K2.6 is a reasoning model: about 94%
  of its output tokens are internal reasoning. Qwen3-235B was 3.5× faster per
  article on the same articles but found 4 events to Kimi's 6, and each model
  made a different error. The eval harness is how to settle it.

## What the measurements say

The eval harness ([`evals/README.md`](../evals/README.md)) scores the same `run_once` the CLI calls, against a
corpus of 20 articles → 10 events / 18 mentions labeled independently of the
pipeline's own output. Tavily responses are replayed from disk; inference runs
live at temperature 0. The results are *comparable, not reproducible*:
temperature 0 constrains sampling but doesn't eliminate GPU, batching, or
MoE-routing variation. Stochastic metrics are reported as median [min–max]
over three repeats, and a difference counts as real only if the two arms'
ranges don't overlap — a rule stated above the table, before the numbers.

The baseline arm is a naive tracker — no dedup, no materiality filter, no
verification, no cross-run memory — run through the same code path via stage
flags, not a fork. The full matrix was 12 executions in 17m41s. Full table:
[`evals/results/ecosystem/RESULTS.md`](../evals/results/ecosystem/RESULTS.md).

- **Novelty false-positive rate: baseline 1, treatment 0**, in each of three
  repeats, not only the median. Baseline's 100% is true by construction, and
  on a corpus this size the rate rests on 3–5 matched repeat events per trial:
  a real result, not a large-sample one.
- **Most other differences fell inside the noise band.** Clustering,
  detection, and date accuracy all overlapped between arms. The remaining
  real differences are cost: treatment uses about 38% more input tokens, the
  expected price of verification.
- **Clustering link F1 is 0.143 — the weakest number.** Diagnosed against
  saved trial data: separate per-article extraction calls produce slightly
  different `event_type` and headline wording for one real event, and
  clustering's exact-match rule refuses to link them. Re-clustering the same
  persisted records with the `event_type` gate dropped and the title
  threshold lowered to 0.35 — the change already made to novelty matching for
  the same reason — recovers F1 to 0.471, with precision unchanged at 1.0 and
  fragmentation cut from 4 to 1. That is offline evidence, not a live re-run,
  so it is a diagnosis rather than a result.
- **Claim support is not measured.** The support rate the system reports is
  the verifier grading its own verdicts; checking whether those verdicts are
  right needs a second, independent labeling pass.

## Known limits

- **Clustering under-merges.** The root cause is found and a fix is quantified
  offline at F1 0.471, but not yet applied.
- **Claim support is self-reported.** An independent check needs a second
  labeling pass.
- **The corpus is a regression harness, not a benchmark.** 20 articles
  supports "did this get worse", not statistical generality — and one gold
  event contributes 46% of all clustering links.
- **Injection resistance is not measured.** The control ships; the
  adversarial measurement was designed but not built.
- **Scheduling is a design property, not a feature.** `run_once` takes every
  collaborator as an argument and holds no scheduler concepts, so any
  external scheduler can drive it — but none ships here.

## Tracing

Every `signalbrief run` emits an OpenTelemetry trace using the GenAI semantic
conventions. Setting
`OTEL_EXPORTER_OTLP_ENDPOINT` exports to Phoenix, Langfuse, Jaeger, Tempo, or
Honeycomb with no code change, and a test keeps vendor SDKs out of `src/`. One
`run_id` joins Tavily's usage logs (`X-Session-Id`), the trace, and the brief,
so any line in a brief can be followed back to the retrieval and model calls
that produced it.
