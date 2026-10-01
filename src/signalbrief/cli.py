from __future__ import annotations

import importlib.util
import os
import subprocess
import tempfile
import uuid
from datetime import date, datetime, timezone
from pathlib import Path

import typer
from dotenv import load_dotenv
from rich.console import Console

from signalbrief import obs
from signalbrief.config import load_config
from signalbrief.eval import fixtures as fx
from signalbrief.eval.labels import build_worksheet, write_article_texts
from signalbrief.llm import LLM
from signalbrief.pipeline.render import render_brief
from signalbrief.run import StageFlags, run_once
from signalbrief.state import StateStore, state_path_for
from signalbrief.tavily import (
    LiveTavilyClient, RecordingTavilyClient, load_fixture, save_fixture,
)

app = typer.Typer(add_completion=False, help="Scheduled company news tracker.")
console = Console()


@app.callback()
def main() -> None:
    """Scheduled company news tracker."""
    # This callback exists to stop Typer collapsing a single-command app into
    # a bare command. Without it `signalbrief --help` renders as
    # "Usage: run [OPTIONS]" with no subcommand, and `signalbrief run --config
    # x` fails with "unexpected extra argument (run)". It also keeps room for
    # the `eval` and `capture` commands.


@app.command()
def run(
    config: str = typer.Option(..., "--config", help="Path to a tracker config YAML."),
    out: str = typer.Option("briefs", "--out", help="Directory to write the brief into."),
    state_root: str = typer.Option(".signalbrief_state", "--state-root",
                                   help="Directory holding per-config state."),
    no_verify: bool = typer.Option(False, "--no-verify", help="Skip claim verification."),
    no_novelty: bool = typer.Option(False, "--no-novelty",
                                    help="Skip novelty suppression; report everything."),
    trace_console: bool = typer.Option(
        False, "--trace-console",
        help="Print the full OpenTelemetry JSON for every span."),
) -> None:
    """Produce one brief for a config."""
    load_dotenv()

    config_path = Path(config)
    if not config_path.exists():
        console.print(f"[red]Config not found:[/red] {config_path}")
        raise typer.Exit(code=1)

    cfg = load_config(config_path)
    run_id = uuid.uuid4().hex[:12]
    now = datetime.now(timezone.utc)

    try:
        client = LiveTavilyClient(os.environ["TAVILY_API_KEY"], run_id=run_id,
                                  project_id=cfg.project_id)
        llm = LLM(model=cfg.model)
    except KeyError as exc:
        console.print(f"[red]Missing environment variable:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    state = StateStore(state_path_for(cfg.name, state_root))
    flags = StageFlags(verify=not no_verify, novelty=not no_novelty)

    # Tracing is on by default and costs nothing to switch off: the compact
    # tree prints at the end, and OTLP export activates by itself when
    # OTEL_EXPORTER_OTLP_ENDPOINT is set -- Phoenix, Langfuse, Jaeger, Tempo,
    # and Honeycomb all work with no code change.
    obs.setup_tracing(console_json=trace_console)
    try:
        console.print(f"Running [bold]{cfg.name}[/bold] over the last "
                      f"{cfg.window}…")
        brief, store = run_once(cfg, client, llm, state, now=now,
                                stages=flags, run_id=run_id)
        state.save()

        with obs.stage_span("render", events_in=len(brief.new_events)) as span:
            markdown = render_brief(brief, store)
            obs.set_attrs(span, chars=len(markdown))

        out_dir = Path(out)
        out_dir.mkdir(parents=True, exist_ok=True)
        destination = out_dir / f"{now.date().isoformat()}-{cfg.name}.md"
        destination.write_text(markdown)

        console.print(
            f"[green]{len(brief.new_events)} new[/green], "
            f"{len(brief.updated_events)} updated, "
            f"{brief.suppressed_count} suppressed · "
            f"{brief.metrics.latency_ms} ms · wrote {destination}"
        )
        console.print(f"run_id [bold]{brief.run_id}[/bold] · "
                      f"trace {brief.trace_id}")

        summary = obs.trace_summary()
        if summary:
            console.print()
            console.print(summary, highlight=False, markup=False)
    finally:
        # The OTLP path batches and exports on a timer; a CLI process that
        # exits before that timer fires loses whatever is still buffered.
        # Runs unconditionally, including on the exception path, so a failed
        # run's spans -- often the most interesting ones -- are not the
        # spans that get lost.
        obs.shutdown_tracing()


def _git_sha() -> str:
    """Best effort. A capture outside a git checkout is still a valid capture."""
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


@app.command()
def capture(
    config: str = typer.Option(..., "--config", help="Path to a tracker config YAML."),
    window: str = typer.Option("month", "--window",
                               help="Retrieval window for the capture. Wider than the "
                                    "eval window so there is history to split."),
    extract_top_k: int = typer.Option(20, "--extract-top-k",
                                      help="Articles to extract. 20 reaches the "
                                           "20-30 article labeled corpus."),
    split_date: str = typer.Option(None, "--split-date",
                                   help="Cutoff for run1. Defaults to the proposal."),
    from_file: str = typer.Option(None, "--from",
                                  help="Re-derive from an existing capture. No network."),
    out: str = typer.Option("evals/fixtures", "--out"),
    labels_out: str = typer.Option("evals/labels", "--labels-out",
                                   help="Directory for the worksheet and article text."),
) -> None:
    """Capture an eval corpus and derive the run1/run2 pair."""
    load_dotenv()

    config_path = Path(config)
    if not config_path.exists():
        console.print(f"[red]Config not found:[/red] {config_path}")
        raise typer.Exit(code=1)
    cfg = load_config(config_path)
    out_dir = Path(out)

    if from_file:
        raw = load_fixture(from_file)
        captured_at = date.fromisoformat(
            raw.get("meta", {}).get("captured_at", datetime.now(timezone.utc)
                                    .date().isoformat()))
    else:
        run_id = uuid.uuid4().hex[:12]
        now = datetime.now(timezone.utc)
        captured_at = now.date()
        try:
            live = LiveTavilyClient(os.environ["TAVILY_API_KEY"], run_id=run_id,
                                    project_id=cfg.project_id)
            llm = LLM(model=cfg.model)
        except KeyError as exc:
            console.print(f"[red]Missing environment variable:[/red] {exc}")
            raise typer.Exit(code=1) from exc

        recorder = RecordingTavilyClient(live)
        capture_cfg = cfg.model_copy(update={"window": window,
                                             "extract_top_k": extract_top_k})
        state = StateStore(Path(tempfile.mkdtemp()) / "capture.json")
        console.print(f"Capturing [bold]{cfg.name}[/bold] over the last {window}…")
        brief, _ = run_once(capture_cfg, recorder, llm, state, now=now, run_id=run_id)

        raw = dict(recorder.recorded)
        raw["meta"] = {
            "config_name": cfg.name,
            "capture_window": window,
            "eval_window": cfg.window,
            "extract_top_k": extract_top_k,
            "captured_at": captured_at.isoformat(),
            "model": cfg.model,
            "git_sha": _git_sha(),
            # The true retrieval funnel, recorded once from the capture run.
            # Eval trials see only the extractable corpus, so these are the
            # only honest funnel numbers for the whole corpus.
            "funnel": brief.metrics.model_dump(),
        }
        save_fixture(out_dir / f"{cfg.name}_capture.json", raw)

    histogram = fx.publish_histogram(raw)
    console.print("\n[bold]Articles by publish date[/bold]")
    for day in sorted(histogram):
        console.print(f"  {day.isoformat()}  {'#' * histogram[day]} {histogram[day]}")

    proposed = fx.propose_split_date(histogram, captured_at)
    cutoff = date.fromisoformat(split_date) if split_date else proposed
    if not split_date:
        console.print(f"\nProposed split date: [bold]{cutoff.isoformat()}[/bold] "
                      f"(override with --split-date)")

    run1, run2 = fx.split_by_publish_date(raw, cutoff)
    save_fixture(out_dir / f"{cfg.name}_run1.json", run1)
    save_fixture(out_dir / f"{cfg.name}_run2.json", run2)

    run1_articles = len(run1["extract_responses"])
    run2_articles = len(run2["extract_responses"])
    console.print(
        f"\nrun1 [bold]{run1_articles}[/bold] articles · "
        f"run2 [bold]{run2_articles}[/bold] articles · "
        f"fresh [bold]{run2_articles - run1_articles}[/bold] · "
        f"{run1['meta']['undated_excluded']} undated excluded · "
        f"{run2['meta']['unextracted_dropped']} unextracted search results dropped"
    )
    console.print(f"Wrote {out_dir}/{cfg.name}_run1.json and _run2.json")

    labels_dir = Path(labels_out)
    labels_dir.mkdir(parents=True, exist_ok=True)
    write_article_texts(run2, labels_dir / "text")
    worksheet = labels_dir / f"{cfg.name}_events.yaml"
    if worksheet.exists():
        console.print(f"[yellow]{worksheet} exists — not overwriting.[/yellow] "
                      f"Delete it first if you want a fresh worksheet.")
    else:
        worksheet.write_text(build_worksheet(
            run2, config_name=cfg.name,
            capture_path=str(out_dir / f"{cfg.name}_capture.json"),
            split_date=cutoff))
        console.print(f"Wrote {worksheet} — [bold]label this next[/bold] "
                      f"(see evals/README.md)")


@app.command(name="eval", context_settings={"allow_extra_args": True,
                                            "ignore_unknown_options": True})
def eval_command(ctx: typer.Context) -> None:
    """Score the pipeline against hand labels. Run from the repo root.

    Every argument is forwarded to evals/run_eval.py; run
    `uv run python evals/run_eval.py --help` to see them.
    """
    load_dotenv()
    runner_path = Path("evals/run_eval.py")
    if not runner_path.exists():
        console.print(
            f"[red]{runner_path} not found.[/red] `signalbrief eval` resolves the "
            f"harness relative to the working directory — run it from the repo root."
        )
        raise typer.Exit(code=1)

    # Loaded by path, not imported: a console script's sys.path[0] is the venv
    # bin directory and the working directory is never added, so
    # `import evals.run_eval` raises ModuleNotFoundError. Verified 2026-07-31.
    spec = importlib.util.spec_from_file_location("signalbrief_run_eval", runner_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    raise typer.Exit(code=module.main(ctx.args))
