# Evaluation

The harness scores the same `run_once` the CLI calls against hand-labeled
events: frozen retrieval, live inference, three repeats per arm, the full
pipeline against a naive baseline (dedup, materiality filter, verification,
and cross-run memory all off, through the same code path).

## Run it

```bash
uv run signalbrief eval                # synthetic demo corpus, 3 repeats × 2 arms
uv run signalbrief eval --repeats 1    # quicker smoke test
```

Needs `NEBIUS_API_KEY`, because inference runs live. Tavily is not called:
retrieval is replayed from `evals/fixtures/`. Results land in
`evals/results/<config>/`, one JSON per trial plus a rendered `RESULTS.md`.
Only the `ecosystem` results are committed. For every option, run
`uv run python evals/run_eval.py --help`.

## How it's measured

- **Two runs from one capture.** One live capture is split by article publish
  date into `run1` (the world as of a cutoff) and `run2` (everything). `run1`
  builds the novelty state and `run2` is scored against it. The cutoff has to
  sit inside the eval window: otherwise `run2`'s recency filter drops `run1`'s
  events before novelty ever sees them, and the false-positive rate reads zero
  for the wrong reason. `capture` prints a publish-date histogram and proposes
  a cutoff.
- **Labels never come from the pipeline.** The labeling worksheet never shows
  signalbrief's own extraction, because labels anchored on the system being
  scored inflate every metric computed from them. The ecosystem labels were
  AI-drafted from the article text, cross-checked by a second model, then
  reviewed and edited by hand.
- **Labels are per mention.** An article can carry zero, one, or several
  events, and `events: []` is how spurious extraction gets measured. Articles
  are joined by canonical URL, never by evidence id: evidence ids are assigned
  per run, so the same id can mean different articles in `run1` and `run2`.
- **Clustering is scored by pairwise link F1**, because one article can belong
  to more than one real event. A separate one-to-one match between predicted
  and gold events (greedy by Jaccard over their article sets, with
  deterministic tie-breaks) drives date accuracy and novelty, so those metrics
  can't drift apart on what counts as "the same event".
- **A difference counts as real only when the two arms' min–max ranges don't
  overlap** across the three repeats. That rule is a heuristic, not a
  significance test, and `RESULTS.md` states it above the table.
- **Cost is reported in tokens and wall time, never dollars.** No priced rate
  with a source was available, and inventing one would make the most quotable
  number the least trustworthy.
- **Comparable, not reproducible.** Retrieval is replayed exactly; inference
  runs live at temperature 0, which constrains sampling but doesn't eliminate
  run-to-run variation. Metrics upstream of every model call are asserted
  identical across repeats; everything downstream is reported as
  median [min–max].

## What's committed, and why

A real capture holds the full text of every article it retrieved, from
publishers who didn't license it for redistribution. So captured fixtures
(`evals/fixtures/*`) and extracted article text (`evals/labels/text/`) are
gitignored and never committed. From a real capture, only the labels (URLs,
titles, and event fields) and the persisted trial results (whose only article
text is the short evidence quotes a brief would cite) are committed.

The synthetic demo corpus stands in so the harness runs from a fresh clone:
six hand-written articles about fictional companies on reserved `.example`
domains. It covers an event reported in both runs, an event new in `run2`, a
single-outlet event, and an article with no event. Scores on it show the
harness works; they are not a measurement of the pipeline.
`tests/test_demo_corpus.py` fails if a demo fixture contains a URL outside
`.example`, so a real capture can't ship under a `demo_` name by accident.

## Layout

```text
fixtures/demo_{capture,run1,run2}.json   synthetic corpus — fictional companies, .example domains
labels/demo_events.yaml                  labels for the demo corpus
labels/ecosystem_events.yaml             labels for the real corpus (URLs and titles only)
labels/ecosystem_novelty.yaml            derived from the run1/run2 split
results/ecosystem/RESULTS.md             measured results on the real corpus
results/ecosystem/<arm>-<repeat>.json    the persisted trials behind them
results/ecosystem/label-vs-system.md     labels beside one trial's predictions
```

## Building a real corpus

`signalbrief capture --config <path>` runs a live capture (Tavily and model
spend), proposes a run1/run2 split date, and writes a labeling worksheet plus
the extracted article text. Fill in the worksheet, then run
`signalbrief eval --config <path>`. The capture and the article text stay
local, and `.gitignore` excludes them.

## Ecosystem results

[`results/ecosystem/RESULTS.md`](results/ecosystem/RESULTS.md) was measured
on a 20-article capture of AI-industry news taken on 2026-07-31. That capture
isn't in this repository, so those numbers can be read but not re-rendered
from a fresh clone. With a local copy of the capture in `evals/fixtures/`
(where it stays ignored), `--no-run` and `--rescore` work unchanged.
