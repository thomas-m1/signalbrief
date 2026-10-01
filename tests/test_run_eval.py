import importlib.util
from datetime import date
from pathlib import Path

from signalbrief.config import Config
from signalbrief.eval.labels import GoldEvent, LabelSet, Mention


def _load_runner():
    """Loaded by path, exactly as the CLI does it."""
    spec = importlib.util.spec_from_file_location(
        "run_eval", Path("evals/run_eval.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_degradation_breakdown_isolates_the_retrieve_filter_artifact():
    """Restricting fixtures to the extracted corpus makes most planned
    queries' results empty after filtering -- not a live failure. Found live:
    60 of 63 degradations in the first full matrix run were this artifact and
    only 3 were real (a genuinely empty model response)."""
    runner = _load_runner()
    degraded = [
        {"stage": "retrieve", "subject": "q1", "reason": "no results"},
        {"stage": "retrieve", "subject": "q2", "reason": "no results"},
        {"stage": "events", "subject": "E7",
         "reason": "1 validation error for ExtractedEvents\n  Invalid JSON"},
    ]

    breakdown = runner._degradation_breakdown(degraded)

    assert breakdown == {"degradations_retrieve_filtered": 2, "degradations_real": 1}


def test_baseline_arm_disables_the_four_judgment_stages():
    runner = _load_runner()

    baseline = runner.ARMS["baseline"]

    assert (baseline.dedup, baseline.materiality_filter,
            baseline.verify, baseline.novelty) == (False, False, False, False)
    assert runner.ARMS["treatment"].novelty is True


def test_each_trial_gets_its_own_state_so_novelty_cannot_leak(tmp_path):
    """Repeat 2 must not see repeat 1's memory. If it did, every repeat after
    the first would suppress everything and the variance band would be a lie."""
    runner = _load_runner()

    first = runner.trial_state_path("treatment", 1)
    second = runner.trial_state_path("treatment", 2)

    assert first != second


def test_a_trial_uses_the_fixtures_own_extract_top_k_not_the_configs(tmp_path):
    """configs/*.yaml's extract_top_k is a live-run default (e.g. 15); the
    fixture's meta carries what capture actually used (e.g. 20). Without the
    override, rank_for_extraction silently caps every trial at the smaller
    config value, permanently excluding whichever labeled articles rank
    lowest -- found live, where it made two gold events undetectable no
    matter how the pipeline performed."""
    runner = _load_runner()
    cfg = Config(name="t", watchlist=["Alpha"], window="week", extract_top_k=1)
    two_articles = {
        "planned_queries": ["q"],
        "search_responses": {"q": {"results": [
            {"url": "https://a.com/1", "title": "Alpha raises", "score": 0.9,
             "published_date": "2026-07-20"},
            {"url": "https://b.com/2", "title": "Alpha ships", "score": 0.1,
             "published_date": "2026-07-20"},
        ]}},
        "extract_responses": {
            "https://a.com/1": {"url": "https://a.com/1", "raw_content": "Alpha raised money."},
            "https://b.com/2": {"url": "https://b.com/2", "raw_content": "Alpha shipped a thing."},
        },
        "meta": {"split_date": "2026-07-25", "captured_at": "2026-07-31",
                 "extract_top_k": 2},
    }
    labels = LabelSet(articles={}, events={})

    trial = runner.run_trial(cfg, (two_articles, two_articles), labels, set(),
                             arm="baseline", repeat=1, llm_factory=runner.NullLLM,
                             results_dir=tmp_path)

    # Both articles reachable despite cfg.extract_top_k == 1.
    assert set(trial["evidence_tables"]["run2"].values()) == {
        "https://a.com/1", "https://b.com/2"}


def test_a_trial_records_the_evidence_id_table_for_both_executions(tmp_path):
    runner = _load_runner()
    cfg = Config(name="t", watchlist=["Alpha"], window="week")
    pair = (
        {"planned_queries": ["q"],
         "search_responses": {"q": {"results": [
             {"url": "https://a.com/1", "title": "Alpha raises", "score": 0.9,
              "published_date": "2026-07-20"}]}},
         "extract_responses": {"https://a.com/1": {"url": "https://a.com/1",
                                                   "raw_content": "Alpha raised money."}},
         "meta": {"split_date": "2026-07-25", "captured_at": "2026-07-31"}},
    ) * 2
    labels = LabelSet(
        articles={"https://a.com/1": [Mention(
            url_key="https://a.com/1", event_id="EV1", entity="Alpha",
            event_type="funding", announcement_date=date(2026, 7, 20), amount=None)]},
        events={"EV1": GoldEvent(event_id="EV1", entity="Alpha",
                                 event_type="funding",
                                 announcement_date=date(2026, 7, 20),
                                 url_keys=frozenset({"https://a.com/1"}))})

    trial = runner.run_trial(cfg, pair, labels, set(), arm="baseline", repeat=1,
                             llm_factory=runner.NullLLM, results_dir=tmp_path)

    assert "run1" in trial["evidence_tables"]
    assert "run2" in trial["evidence_tables"]
    assert (tmp_path / "baseline-1.json").exists()


def test_eval_outputs_default_to_a_directory_per_config():
    """Running the demo corpus must never overwrite the committed ecosystem
    results, so no default output path is shared across configs."""
    runner = _load_runner()

    assert runner.output_paths("demo", None, None) == (
        Path("evals/results/demo"), Path("evals/results/demo/RESULTS.md"))
    assert runner.output_paths("ecosystem", None, None) == (
        Path("evals/results/ecosystem"),
        Path("evals/results/ecosystem/RESULTS.md"))


def test_explicit_eval_output_paths_win_over_the_defaults():
    runner = _load_runner()

    assert runner.output_paths("demo", "tmp/r", "tmp/R.md") == (
        Path("tmp/r"), Path("tmp/R.md"))
    assert runner.output_paths("demo", "tmp/r", None) == (
        Path("tmp/r"), Path("tmp/r/RESULTS.md"))


def test_a_missing_fixture_explains_itself_instead_of_crashing(tmp_path, capsys):
    """A fresh clone has no ecosystem capture. Asking for it should
    say why and where to look, not raise FileNotFoundError from json."""
    runner = _load_runner()

    code = runner.main(["--config", "configs/ecosystem.yaml",
                        "--fixtures", str(tmp_path), "--no-run"])

    assert code == 1
    err = capsys.readouterr().err
    assert "ecosystem_run1.json" in err
    assert "evals/README.md" in err


def test_no_run_without_persisted_trials_explains_itself(tmp_path, capsys):
    """`--no-run` re-renders persisted trials. On a fresh clone there are none,
    and an empty table with exit 0 reads as a result rather than a mistake."""
    runner = _load_runner()
    out = tmp_path / "RESULTS.md"

    code = runner.main(["--no-run", "--results", str(tmp_path / "none"),
                        "--out", str(out)])

    assert code == 1
    assert "No persisted trials" in capsys.readouterr().err
    assert not out.exists()


def test_a_malformed_pair_explains_itself(capsys):
    """`--pair run1` (no comma) used to die on tuple unpacking."""
    runner = _load_runner()

    code = runner.main(["--pair", "run1"])

    assert code == 1
    err = capsys.readouterr().err
    assert "--pair" in err and "run1,run2" in err


def test_a_missing_config_explains_itself(capsys):
    """A typo in --config used to surface as a FileNotFoundError traceback."""
    runner = _load_runner()

    code = runner.main(["--config", "configs/does-not-exist.yaml"])

    assert code == 1
    assert "configs/does-not-exist.yaml" in capsys.readouterr().err


def test_a_live_run_without_the_model_key_explains_itself(tmp_path, monkeypatch,
                                                         capsys):
    """The README's first eval command on a fresh clone. Without the key it
    ended in a KeyError traceback from inside the model client."""
    monkeypatch.delenv("NEBIUS_API_KEY", raising=False)
    runner = _load_runner()
    results = tmp_path / "results"

    code = runner.main(["--repeats", "1", "--results", str(results)])

    assert code == 1
    assert "NEBIUS_API_KEY" in capsys.readouterr().err
    assert not results.exists()
