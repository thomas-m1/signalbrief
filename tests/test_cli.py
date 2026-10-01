import json

from typer.testing import CliRunner

from signalbrief.cli import app

runner = CliRunner()


def _write_config(tmp_path):
    path = tmp_path / "t.yaml"
    path.write_text("name: t\nwatchlist: [Anthropic]\nlens: funding\n")
    return path


def _stub_cli(monkeypatch, seen):
    """Wire the CLI's two live constructors to stubs. No network, no keys."""

    class FakeClient:
        def __init__(self, api_key, run_id, project_id=None, max_retries=3):
            seen["session_id"] = run_id
            self.session_id = run_id

        def search(self, query, **kwargs):
            return {"results": []}

        def extract(self, urls):
            return {"results": []}

    class FakeLLM:
        # No `counter` attribute, matching StubLLM in test_run.py. run_once
        # guards its token reads with hasattr(llm, "counter"), so a stub
        # without one reports zero tokens; a stub WITH one set to None would
        # pass the guard and then crash on .input_tokens.
        def __init__(self, model=""):
            pass

        def structured(self, schema, system, user):
            # The only call a zero-result run makes: query planning happens
            # before retrieval, so it runs even when nothing comes back.
            assert schema.__name__ == "PlannedQueries"
            return schema(queries=["anthropic funding"])

    monkeypatch.setattr("signalbrief.cli.LiveTavilyClient", FakeClient)
    monkeypatch.setattr("signalbrief.cli.LLM", FakeLLM)
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")


def test_help_lists_the_run_command():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "run" in result.stdout


def test_run_help_documents_the_config_option():
    result = runner.invoke(app, ["run", "--help"])
    assert result.exit_code == 0
    assert "--config" in result.stdout


def test_missing_config_file_exits_nonzero_with_a_readable_message(tmp_path):
    result = runner.invoke(app, ["run", "--config", str(tmp_path / "nope.yaml")])
    assert result.exit_code != 0
    assert "not found" in result.stdout.lower()


def test_help_lists_the_capture_command():
    result = runner.invoke(app, ["--help"])
    assert "capture" in result.stdout


def test_run_uses_one_id_for_tavily_and_the_brief(monkeypatch, tmp_path):
    # The correlation bug this task exists to fix: before it, the brief's
    # run_id and the X-Session-Id sent to Tavily were two different uuids, so
    # the "join key between Tavily usage logs and your traces" joined
    # nothing.
    seen = {}
    _stub_cli(monkeypatch, seen)

    result = runner.invoke(app, [
        "run", "--config", str(_write_config(tmp_path)),
        "--out", str(tmp_path / "briefs"),
        "--state-root", str(tmp_path / "state"),
    ])

    assert result.exit_code == 0, result.stdout
    (written,) = list((tmp_path / "briefs").glob("*.md"))
    assert seen["session_id"] in written.read_text()
    assert seen["session_id"] in result.stdout


def test_run_prints_a_trace_tree(monkeypatch, tmp_path):
    _stub_cli(monkeypatch, {})
    result = runner.invoke(app, [
        "run", "--config", str(_write_config(tmp_path)),
        "--out", str(tmp_path / "briefs"),
        "--state-root", str(tmp_path / "state"),
    ])

    assert result.exit_code == 0, result.stdout
    assert "signalbrief.run" in result.stdout
    assert "event_extract" in result.stdout


def test_trace_console_flag_is_documented():
    result = runner.invoke(app, ["run", "--help"])
    assert "--trace-console" in result.stdout


def test_capture_from_an_existing_file_rederives_the_pair_without_network(tmp_path):
    # --from is the whole reason re-choosing a split date is cheap: it must
    # not construct a Tavily client at all.
    capture = {
        "planned_queries": ["q"],
        "search_responses": {"q": {"results": [
            {"url": "https://a.com/1", "published_date": "2026-07-20"},
            {"url": "https://b.com/2", "published_date": "2026-07-30"},
        ]}},
        "extract_responses": {
            "https://a.com/1": {"url": "https://a.com/1", "raw_content": "one"},
            "https://b.com/2": {"url": "https://b.com/2", "raw_content": "two"},
        },
        "meta": {"config_name": "ecosystem", "captured_at": "2026-07-31"},
    }
    source = tmp_path / "ecosystem_capture.json"
    source.write_text(json.dumps(capture))
    out = tmp_path / "fixtures"

    result = runner.invoke(app, [
        "capture", "--config", "configs/ecosystem.yaml",
        "--from", str(source), "--split-date", "2026-07-25",
        "--out", str(out), "--labels-out", str(tmp_path / "labels"),
    ])

    assert result.exit_code == 0, result.output
    run1 = json.loads((out / "ecosystem_run1.json").read_text())
    run2 = json.loads((out / "ecosystem_run2.json").read_text())
    assert list(run1["extract_responses"]) == ["https://a.com/1"]
    assert len(run2["extract_responses"]) == 2
    assert run1["meta"]["split_date"] == "2026-07-25"
    # Worksheet generation is wired to --labels-out, not a hardcoded path --
    # otherwise every test invocation with the real config would write into
    # the actual repo's evals/labels/ and clobber a real worksheet.
    assert (tmp_path / "labels" / "ecosystem_events.yaml").exists()


def test_eval_reports_a_missing_runner_clearly(tmp_path, monkeypatch):
    # The runner is loaded by path because a console script's sys.path[0] is
    # the venv bin directory and CWD is never added -- import evals.run_eval
    # raises ModuleNotFoundError. Verified 2026-07-31.
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(app, ["eval"])

    assert result.exit_code == 1
    assert "run_eval.py" in result.output


def test_capture_prints_the_publish_date_histogram(tmp_path):
    capture = {
        "planned_queries": ["q"],
        "search_responses": {"q": {"results": [
            {"url": "https://a.com/1", "published_date": "2026-07-20"},
        ]}},
        "extract_responses": {"https://a.com/1": {"url": "https://a.com/1",
                                                  "raw_content": "one"}},
        "meta": {"config_name": "ecosystem", "captured_at": "2026-07-31"},
    }
    source = tmp_path / "ecosystem_capture.json"
    source.write_text(json.dumps(capture))

    result = runner.invoke(app, [
        "capture", "--config", "configs/ecosystem.yaml",
        "--from", str(source), "--out", str(tmp_path / "fixtures"),
        "--labels-out", str(tmp_path / "labels"),
    ])

    assert result.exit_code == 0, result.output
    assert "2026-07-20" in result.output
    assert "1" in result.output
