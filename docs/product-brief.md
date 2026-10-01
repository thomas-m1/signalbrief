# signalbrief — Product Brief

## Who it is for

An analyst or operator who tracks a fixed set of companies as part of their job
— a competitive-intelligence function, a partnerships team watching the
ecosystem around a platform, a consulting team doing ongoing account
monitoring. Today they do this by reading news manually: subscribing to
alerts, skimming a feed, or googling each company on a cadence. It is
unglamorous, repetitive work that does not get easier as the watchlist grows.

## The problem

Manual tracking has three failure modes that get worse with scale, not better:

1. **It does not scale.** Watching six companies by hand is tedious. Watching
   sixty is a full-time job.
2. **It re-reads the same event dozens of times.** A single funding
   announcement is often covered by TechCrunch, Reuters, Bloomberg, and thirty
   outlets reprinting the press release. A human (or a naive script) re-reads
   the same fact over and over instead of seeing it once.
3. **It has no memory.** Every check starts from zero. Nothing distinguishes
   "this happened since I last looked" from "this is the same story I already
   saw last week, reworded by a different outlet."

## What it does

signalbrief is a scheduled tracker. You configure a **watchlist** of entities
and, optionally, a **lens** — a topic filter describing what kind of news
matters ("funding, product launches, and leadership changes"). Each run
produces a markdown brief containing only what is genuinely new since the
last run, with every claim traceable to the source that supports it.

The same watchlist and lens mechanism generalizes to any domain a customer
cares about — company news is the flagship use case, but the underlying
machinery does not know or care that "OpenAI" is a company rather than, say,
an NBA team being tracked for injury news.

## Value

Two claims, and both are things a system can get wrong in ways that erode
trust quickly if left unmeasured:

> **It knows what it already told you.** Re-running the tracker does not
> re-surface last week's news under a new headline from a different outlet.

> **It will not tell you something the source did not say.** Every claim in
> the brief is checked against the text of the article that supports it, and
> claims that fail that check are flagged, not silently shipped.

The novelty claim is checked against hand-verified event labels, not
asserted: baseline's novelty false-positive rate is 100% by construction (no
cross-run memory reports every repeat as new); treatment's is 0%, a
difference outside the noise band across three repeats. See
`evals/results/ecosystem/RESULTS.md` for the full table.

The claim-support figure in the same file is, as shipped, self-reported: it
reflects the verifier's own pass/fail verdicts, not an independent check of
whether those verdicts are themselves correct. Closing that gap would need a
second, independent labeling pass that has not been done — stated in
`RESULTS.md`'s own "Not scored here" table rather than
left implicit.

## Success criteria

The system is judged on:

- **Novelty false-positive rate** — how often a previously-reported event
  gets re-surfaced as new. This is the single most damaging failure mode for
  a recurring product: a tracker that repeats itself is a tracker people turn
  off.
- **Claim support rate** — the fraction of claims in a brief that are
  verifiably supported by their cited source, split between mechanically
  checkable claims (amounts, dates) and claims requiring judgment (prose).
- **Clustering F1** — how well the same real-world event, reported by
  multiple outlets, collapses into a single entry rather than fragmenting or
  over-merging.
- **Cost per brief** — token and latency cost, since a tracker that runs on a
  schedule needs to be cheap enough to actually run on a schedule.

## Where it could go

None of what follows is built. Noted here as
illustrative directions, not a committed roadmap — the point worth making is
architectural, not aspirational: `run_once` returns structured `Event` data,
not just rendered markdown, and takes every collaborator as an argument
rather than constructing one itself. Each of the below is a caller wrapping
that same function, not a pipeline rewrite.

- **Delivery beyond a markdown file.** An email digest, a Slack or webhook
  post, or feeding the same structured events into a broader reporting
  pipeline a customer already runs — a weekly ecosystem digest, a BI
  dashboard, a partner-facing newsletter. All consumers of `Brief`'s data,
  not new extraction logic.
- **A UI over the tracker**, rather than one markdown file per run: a
  dashboard tracking a topic or watchlist over time, novelty history,
  verification status per claim — reading the same state store and
  persisted briefs the pipeline already produces.
- **Multi-stakeholder distribution.** Different teams watching different
  lenses over the same or overlapping watchlists — a partnerships team's
  "who launched what" and a competitive-intel team's "who raised money"
  over the same companies, from one shared pipeline instead of duplicated
  tooling per team.
- **Topics, not only companies.** The watchlist/lens mechanism is already
  domain-general (`configs/nba.yaml` proves this with no code change), so
  keeping an organization current on a topic it cares about — a
  regulatory area, a technology trend, a competitor's category — is a
  config, not a rewrite.

Nearer-term than any of the above: measuring (not just shipping) the
prompt-injection control, and a scheduler actually invoking this on a
cadence — see the README's roadmap.

## Scope and non-scope

**In scope:**

- Tracking a configured watchlist of entities, optionally filtered by a
  topic lens, producing a cited brief of what changed since the last run.
- Deduplication of syndicated coverage and clustering of the same underlying
  event across outlets.
- Two-tier verification of claims against their cited sources.
- Vendor-neutral tracing and an evaluation harness measuring the above.

**Out of scope:**

- Ad-hoc question answering. signalbrief is not a general research assistant
  — it is a recurring tracker with a fixed, scheduled unit of work.
- Acting on the world. signalbrief reads the web and writes a brief; it does
  not take actions on a customer's behalf.
- Full reproducibility of every run. Retrieval is frozen for evaluation, but
  live inference — even at temperature 0 — is controlled, not deterministic.
