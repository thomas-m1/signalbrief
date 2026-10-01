# signalbrief

[![tests](https://github.com/thomas-m1/signalbrief/actions/workflows/tests.yml/badge.svg)](https://github.com/thomas-m1/signalbrief/actions/workflows/tests.yml)

signalbrief tracks a watchlist — companies, sports teams, anything with a name
and a news cycle — and writes a markdown brief of what's new since the last
run. It remembers what it already reported so repeats stay out of the next
brief, groups coverage of the same event from different outlets, and checks
every claim against the article it came from, showing failed checks instead
of hiding them.

Retrieval uses [Tavily](https://tavily.com) search and extract. The three
steps that need judgment — planning queries, extracting events, and checking
claims — call an LLM on [Nebius Token Factory](https://tokenfactory.nebius.com)
(Kimi K2.6 by default).

## What a brief looks like

One entry from [`examples/briefs/2026-07-31-ecosystem.md`](examples/briefs/2026-07-31-ecosystem.md):

```markdown
### Anthropic Launches $200 Million Fund to Study How Economies Can Adapt to AI Disruption

**Anthropic** · launch · amount $200 million · announced 2026-07-26 (day) · event date 2026-07-26 (day) · materiality 0.90 · verification: partial

> We’re committing $200 million to the fund to support ambitious external research on interventions to prepare society for the economic impacts of AI. [E2]

- check (amount, passed): matched in source
- check (date, failed): no source date within 2026-07-26..2026-07-26
- check (prose, passed): The article states that Anthropic is committing $200 million to the fund to support ambitious external research on interventions to prepare society for the economic impacts of AI.

Sources:
  - [E2] Anthropic Launches $200 Million Fund to Study How Economies Can Adapt to AI Disruption | The Economic Misfit — https://theeconomicmisfit.com/2026/07/26/anthropic-launches-200-million-fund-to-study-how-economies-can-adapt-to-ai-disruption
```

The amount and the prose claim were found in the source. The date check found
no matching date in the article text, so the entry is marked `partial` rather
than `supported`.

## Quickstart

Requires Python 3.11+, [`uv`](https://docs.astral.sh/uv/), a
[Tavily](https://app.tavily.com) API key, and a
[Nebius Token Factory](https://tokenfactory.nebius.com) API key.

```bash
uv sync
cp .env.example .env   # fill in TAVILY_API_KEY and NEBIUS_API_KEY
uv run signalbrief run --config configs/ecosystem.yaml
```

This writes `briefs/<date>-ecosystem.md` and prints a compact trace of every
pipeline stage. State is kept per config in `.signalbrief_state/`, so the next
run reports only what changed.

`configs/` has three tracker examples: `ecosystem.yaml` (AI companies),
`due-diligence.yaml` (data-infrastructure companies), and `nba.yaml`
(basketball teams, for injury news). Same code, different config.
`demo.yaml` is different: its companies are fictional and exist only for the
bundled evaluation corpus (see [Evaluation](#evaluation)), so don't run it
against live search.

## Configuring a tracker

A config is one YAML file: a watchlist, an optional lens, and a few retrieval
knobs.

```yaml
name: my-watchlist                 # names the state file and label file
watchlist: [Acme Corp, Globex, Initech]   # entities to track
lens: "funding, product launches, and leadership changes"  # optional
window: week                       # day | week | month | year — how far back to look
max_results_per_query: 10          # Tavily /search results per generated query
extract_top_k: 15                  # how many ranked results get /extract'd — the main cost lever
exclude_domains: [instagram.com]   # optional, filtered at Tavily /search
materiality_floor: 0.3             # optional — drop events scoring below this (0-1)
model: moonshotai/Kimi-K2.6        # optional — override the default LLM
```

`watchlist` and `lens` are each optional, but at least one is required. A
lens-only config tracks a topic across whatever entities show up. Other
optional fields: `include_domains`, `project_id` (tags Tavily's usage logs
for this config), `max_concurrency` (default 5). `window` does double duty:
it's the `time_range` sent to Tavily's `/search`, and the cutoff the
pipeline's own recency filter applies to each event's announcement date.
Retrieval, extraction, clustering, and novelty are domain-agnostic; the one
place the domain shows through is the `event_type` vocabulary, which is
business-news shaped, so events outside that shape mostly land in `other`.

## Commands

| Command | What it does |
| --- | --- |
| `signalbrief run --config <path>` | Produce one brief. |
| `signalbrief capture --config <path>` | Record a Tavily corpus for evaluation. Live API calls; see [`evals/README.md`](evals/README.md). |
| `signalbrief eval` | Score the pipeline against labeled events. Defaults to the bundled synthetic corpus. Run from the repo root; `uv run python evals/run_eval.py --help` lists its options. |

`run --no-verify` and `run --no-novelty` disable those stages for debugging;
`run --out` and `run --state-root` relocate the brief and the state file.
`run --trace-console` prints the full OpenTelemetry JSON for every span
instead of the compact tree.

## How it works

`run_once` runs nine stages in a fixed order:

1. **plan** — turn the watchlist and lens into search queries (LLM)
2. **retrieve** — Tavily `/search` over the configured window
3. **dedup** — drop repeated URLs and near-identical headlines
4. **extract** — Tavily `/extract` full text for the top-ranked articles
5. **event-extract** — pull dated, typed events from one article at a time (LLM)
6. **recency** — keep events announced inside the window
7. **cluster** — merge coverage of the same event from different outlets
8. **verify** — check amounts and dates by string match, prose claims with an LLM judge
9. **novelty** — compare against earlier runs: new, updated, or already reported

There's no agent loop: the order never changes, so there is nothing for a
model to decide. Each stage is an OpenTelemetry span; set
`OTEL_EXPORTER_OTLP_ENDPOINT` to export traces to Phoenix, Langfuse, Jaeger,
Tempo, or Honeycomb. [`docs/design.md`](docs/design.md) explains the
reasoning, and [`docs/architecture.md`](docs/architecture.md) covers the data
flow and state lifecycle.

## Evaluation

The harness replays frozen Tavily responses and runs inference live, three
repeats per arm. It compares the full pipeline against a naive baseline
(dedup, materiality filter, verification, and cross-run memory all off),
through the same code path.

On a 20-article, 10-event hand-labeled corpus of AI-industry news:

- **Novelty false-positive rate: 100% → 0%.** The baseline re-reports every
  repeated story, by construction; the tracker re-reported none, in all three
  repeats.
- **Most other differences were inside the noise band**, and are reported
  that way.
- **Clustering is the weak spot**: link F1 is 0.143. The cause is diagnosed,
  and a fix recovers 0.471 on saved output, but it hasn't been re-run live.

Full table and caveats:
[`evals/results/ecosystem/RESULTS.md`](evals/results/ecosystem/RESULTS.md).
That corpus isn't in the repository because it contains third-party article
text. A
small synthetic corpus ships instead, so `uv run signalbrief eval` works from
a fresh clone. It needs `NEBIUS_API_KEY`, but not a Tavily key. See
[`evals/README.md`](evals/README.md).

## Known limitations

- **Clustering under-merges** coverage of one event from different outlets
  (above).
- **Claim support is self-reported.** The rate is the verifier grading its own
  verdicts; an independent check needs a second labeling pass.
- **Prompt-injection resistance is not measured.** Article text is wrapped in
  a delimited envelope and that control is unit-tested, but its effect on a
  live model hasn't been measured.
- **No built-in scheduler.** `run_once` is scheduler-independent; run the CLI
  from cron or CI.
- **Nebius only.** The model is configurable, but only models served by
  Nebius Token Factory are supported.

## Roadmap

- Apply the clustering fix and re-run the evaluation.
- Scheduled runs.
- More inference providers.
- Delivery beyond a markdown file: email, Slack, or a webhook.

## Documentation

- [`docs/design.md`](docs/design.md): why it's built this way, the decisions and their alternatives, and what the measurements say
- [`docs/architecture.md`](docs/architecture.md): stages, data flow, state lifecycle, observability, security boundaries
- [`docs/product-brief.md`](docs/product-brief.md): who it's for and what success looks like
- [`evals/README.md`](evals/README.md): running and extending the evaluation

## Development

```bash
uv run pytest -q
```

The test suite needs no API keys.

## License

[MIT](LICENSE)
