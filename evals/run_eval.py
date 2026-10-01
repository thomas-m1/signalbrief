"""signalbrief evaluation harness.

Orchestration only. Every scoring decision lives in signalbrief.eval.scorer,
which is unit-tested without fixtures or network; this file wires fixtures to
run_once, repeats the matrix, and persists raw trials.

Run as `uv run signalbrief eval`, or directly with
`uv run python evals/run_eval.py --help`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path

from signalbrief.config import load_config
from signalbrief.eval import fixtures as fx
from signalbrief.eval.labels import load_labels, seen_in_run1
from signalbrief.eval.scorer import predictions_from_events, score
from signalbrief.llm import LLM
from signalbrief.models import Event
from signalbrief.run import StageFlags, run_once
from signalbrief.state import StateStore
from signalbrief.tavily import FixtureTavilyClient, load_fixture

ARMS: dict[str, StageFlags] = {
    "treatment": StageFlags(),
    # A naive tracker, through the same code path rather than a fork.
    # Its novelty false-positive rate is 100% by construction: a tracker with
    # no cross-run memory reports every repeat as new.
    "baseline": StageFlags(dedup=False, materiality_filter=False,
                           verify=False, novelty=False),
}


class NullLLM:
    """Test double: returns no events. Never used in a real run."""

    model_name = "null"

    class _Counter:
        input_tokens = 0
        output_tokens = 0

    def __init__(self) -> None:
        self.counter = self._Counter()

    def structured(self, schema, system, user):
        return schema()


def trial_state_path(arm: str, repeat: int) -> Path:
    """A fresh state file per trial.

    Novelty memory leaking from repeat 1 into repeat 2 would make every later
    repeat suppress everything, and the variance band would be measuring the
    leak rather than the model.
    """
    root = Path(tempfile.mkdtemp(prefix=f"signalbrief-eval-{arm}-{repeat}-"))
    return root / "state.json"


def _evidence_table(store) -> dict[str, str]:
    return {item.id: item.source.url for item in store.items}


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def _degradation_breakdown(degraded: list[dict]) -> dict[str, int]:
    """Split degradations into a fixture-methodology artifact and real failures.

    Restricting fixtures to only the extracted, labeled corpus
    (eval.fixtures.filter_to_extractable) means most planned queries' results
    lists end up empty after filtering -- a query the live capture DID return
    results for, just not any that survived into the labeled 20 articles.
    That is a side effect of scoping the corpus, not a live retrieval
    failure, and within fixture replay specifically it is the ONLY way a
    "retrieve: no results" degradation can occur: RecordingTavilyClient only
    records a query if Tavily actually returned something for it, so an empty
    results list here can only be the post-filter state, never a genuine
    empty live response. Found live: 60 of 63 degradations across the first
    full matrix run were this artifact; only 3 were real (an empty model
    response, a known intermittent issue with the Kimi endpoint).
    Counting them together would misrepresent live reliability.
    """
    artifact = sum(1 for d in degraded
                   if d["stage"] == "retrieve" and d["reason"] == "no results")
    return {
        "degradations_retrieve_filtered": artifact,
        "degradations_real": len(degraded) - artifact,
    }


def run_trial(cfg, pair, labels, seen, *, arm: str, repeat: int,
              llm_factory=LLM, results_dir: Path) -> dict:
    """One trial: run1 builds state, run2 is scored against it."""
    run1_fixture, run2_fixture = pair
    meta = run2_fixture.get("meta", {})
    split_date = date.fromisoformat(meta["split_date"])
    captured_at = date.fromisoformat(meta["captured_at"])
    queries = run2_fixture.get("planned_queries", [])
    flags = ARMS[arm]

    # The base config's extract_top_k (configs/*.yaml, e.g. 15) is a live-run
    # default, not the eval corpus size. capture wrote its own top_k into the
    # fixture's meta (e.g. 20); without this override, rank_for_extraction
    # silently caps every trial at the config's smaller value, permanently
    # excluding whichever labeled articles rank lowest -- found live: at 15,
    # this corpus loses articles that are the ONLY source for two gold events,
    # capping detection_recall below 100% regardless of pipeline quality.
    eval_cfg = cfg.model_copy(update={
        "extract_top_k": meta.get("extract_top_k", cfg.extract_top_k),
    })

    llm = llm_factory() if llm_factory is NullLLM else llm_factory(model=cfg.model)
    state = StateStore(trial_state_path(arm, repeat))

    executions = {}
    for name, fixture, moment in (("run1", run1_fixture, split_date),
                                  ("run2", run2_fixture, captured_at)):
        client = FixtureTavilyClient(fixture)
        brief, store = run_once(
            eval_cfg, client, llm, state,
            now=datetime.combine(moment, datetime.min.time(), tzinfo=timezone.utc),
            frozen_queries=queries, stages=flags)
        fx.assert_no_misses(client, f"{arm}-{repeat}/{name}")
        state.save()
        executions[name] = (brief, store)

    tables = {name: _evidence_table(store) for name, (_, store) in executions.items()}
    brief2, _ = executions["run2"]
    events2 = brief2.new_events + brief2.updated_events
    # Suppressed events are absent from the Brief by design, so novelty is
    # scored on what the run REPORTED -- which is the number a reader of the
    # brief actually experiences.
    predictions = predictions_from_events(events2, tables["run2"])
    degraded = [d.model_dump() for d in brief2.degraded]
    metrics = score(labels, predictions, seen)
    metrics.update({
        "input_tokens": brief2.metrics.input_tokens,
        "output_tokens": brief2.metrics.output_tokens,
        "latency_ms": brief2.metrics.latency_ms,
        "support_rate": brief2.metrics.support_rate,
        "articles_retrieved": brief2.metrics.articles_retrieved,
        "articles_after_dedup": brief2.metrics.articles_after_dedup,
    })
    metrics.update(_degradation_breakdown(degraded))

    trial = {
        "arm": arm,
        "repeat": repeat,
        "run_ids": {name: brief.run_id for name, (brief, _) in executions.items()},
        "scored_at": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics,
        "evidence_tables": tables,
        "events": {
            name: [event.model_dump(mode="json")
                   for event in (brief.new_events + brief.updated_events)]
            for name, (brief, _) in executions.items()
        },
        "brief": brief2.model_dump(mode="json"),
        "degraded": degraded,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / f"{arm}-{repeat}.json").write_text(json.dumps(trial, indent=2))
    return trial


def output_paths(config_name: str, results: str | None,
                 out: str | None) -> tuple[Path, Path]:
    """Where trials and the rendered table go.

    Per config by default, so running the demo corpus can never overwrite
    the committed ecosystem results.
    """
    results_dir = Path(results) if results else Path("evals/results") / config_name
    out_path = Path(out) if out else results_dir / "RESULTS.md"
    return results_dir, out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="signalbrief evaluation harness")
    parser.add_argument("--config", default="configs/demo.yaml")
    parser.add_argument("--fixtures", default="evals/fixtures")
    parser.add_argument("--labels", default=None)
    parser.add_argument("--results", default=None,
                        help="Trial JSON directory. Defaults to "
                             "evals/results/<config name>/.")
    parser.add_argument("--out", default=None,
                        help="Rendered table. Defaults to <results>/RESULTS.md.")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--arms", default="treatment,baseline")
    parser.add_argument("--pair", default="run1,run2")
    parser.add_argument("--no-run", action="store_true",
                        help="Re-render from persisted trials.")
    parser.add_argument("--rescore", action="store_true",
                        help="Recompute metrics from persisted events. No spend.")
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args(argv)

    if len(args.pair.split(",")) != 2:
        print(f"--pair takes two fixture names separated by a comma "
              f"(got {args.pair!r}), e.g. run1,run2.", file=sys.stderr)
        return 1
    if not Path(args.config).exists():
        print(f"Config not found: {args.config}", file=sys.stderr)
        return 1

    # Imported here rather than at module scope so the runner stays loadable --
    # and unit-testable -- without the renderer, which it only needs at the very
    # end of a run.
    from signalbrief.eval import report as rp

    cfg = load_config(args.config)
    fixtures_dir = Path(args.fixtures)
    labels_path = Path(args.labels or f"evals/labels/{cfg.name}_events.yaml")
    results_dir, out_path = output_paths(cfg.name, args.results, args.out)

    first, second = args.pair.split(",")
    fixture_paths = [fixtures_dir / f"{cfg.name}_{name}.json"
                     for name in (first, second)]
    missing = [str(path) for path in fixture_paths if not path.exists()]
    if missing:
        # Captured corpora are never committed, so on a fresh
        # clone this is the expected state for every config but the demo.
        print(f"Fixture not found: {', '.join(missing)}. Captured corpora "
              f"are not committed -- see evals/README.md. Run "
              f"`signalbrief eval` with no --config for the bundled demo "
              f"corpus.", file=sys.stderr)
        return 1
    pair = (load_fixture(fixture_paths[0]), load_fixture(fixture_paths[1]))

    # Validated against the capture, so a url_key that no longer exists in the
    # corpus is caught here rather than silently scoring as a missed event.
    labels = load_labels(labels_path, capture=pair[1])
    for warning in labels.warnings:
        print(f"WARN {warning}", file=sys.stderr)
    seen = seen_in_run1(labels, pair[0])
    labels_hash = _hash(labels_path)
    arms = args.arms.split(",")

    trials: list[dict] = []
    if args.no_run or args.rescore:
        for path in sorted(results_dir.glob("*.json")):
            trial = json.loads(path.read_text())
            if args.rescore:
                predictions = predictions_from_events(
                    [Event.model_validate(e) for e in trial["events"]["run2"]],
                    trial["evidence_tables"]["run2"])
                trial["metrics"].update(score(labels, predictions, seen))
                # Not label-dependent, but recomputed here too: the harness's
                # only "derive metrics from persisted raw data, no spend" path
                # should stay the one place that logic lives.
                trial["metrics"].update(_degradation_breakdown(trial["degraded"]))
                trial["labels_hash"] = labels_hash
                path.write_text(json.dumps(trial, indent=2))
            elif trial.get("labels_hash") not in (None, labels_hash):
                print(f"{path.name}: scored against different labels. "
                      f"Re-run with --rescore.", file=sys.stderr)
                return 1
            trials.append(trial)
        if not trials:
            print(f"No persisted trials in {results_dir}. Run without "
                  f"--no-run/--rescore first.", file=sys.stderr)
            return 1
    else:
        if "NEBIUS_API_KEY" not in os.environ:
            # Checked up front: the model client reads the key when it is
            # constructed, deep inside the first trial, where a missing key
            # surfaced as a KeyError traceback.
            print("Missing environment variable: 'NEBIUS_API_KEY'. Inference "
                  "runs live; set it in .env (see evals/README.md).",
                  file=sys.stderr)
            return 1
        if args.trace:
            from signalbrief import obs
            obs.setup_tracing()
        for arm in arms:
            for repeat in range(1, args.repeats + 1):
                print(f"{arm} repeat {repeat}…", file=sys.stderr)
                trial = run_trial(cfg, pair, labels, seen, arm=arm, repeat=repeat,
                                  results_dir=results_dir)
                trial["labels_hash"] = labels_hash
                (results_dir / f"{arm}-{repeat}.json").write_text(
                    json.dumps(trial, indent=2))
                trials.append(trial)

    markdown = rp.render(trials, cfg=cfg, meta=pair[1].get("meta", {}),
                         labels=labels)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(markdown)
    print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
