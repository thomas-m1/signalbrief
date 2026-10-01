"""The bundled synthetic eval corpus (see evals/README.md).

Checked without a model: labels validate against the fixtures, the run1/run2
split puts exactly one event in run1, and both arms replay with zero fixture
misses. A live run is `uv run signalbrief eval`.
"""
import importlib.util
from pathlib import Path
from urllib.parse import urlparse

from signalbrief.config import load_config
from signalbrief.eval.labels import load_labels, seen_in_run1
from signalbrief.tavily import load_fixture

FIXTURES = Path("evals/fixtures")
LABELS = Path("evals/labels/demo_events.yaml")


def _load_runner():
    """Loaded by path, exactly as the CLI does it."""
    spec = importlib.util.spec_from_file_location(
        "run_eval", Path("evals/run_eval.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _pair():
    return (load_fixture(FIXTURES / "demo_run1.json"),
            load_fixture(FIXTURES / "demo_run2.json"))


def test_demo_labels_validate_against_the_demo_fixtures():
    _, run2 = _pair()

    labels = load_labels(LABELS, capture=run2)

    assert set(labels.events) == {"EV1", "EV2", "EV3"}
    assert len(labels.articles) == 6


def test_only_the_pre_split_event_was_seen_in_run1():
    run1, run2 = _pair()
    labels = load_labels(LABELS, capture=run2)

    assert seen_in_run1(labels, run1) == {"EV1"}


def test_both_arms_replay_the_demo_corpus_with_zero_fixture_misses(tmp_path):
    runner = _load_runner()
    cfg = load_config("configs/demo.yaml")
    run1, run2 = _pair()
    labels = load_labels(LABELS, capture=run2)
    seen = seen_in_run1(labels, run1)

    for arm in ("treatment", "baseline"):
        # run_trial raises FixtureMiss on any miss, so finishing is the check.
        trial = runner.run_trial(cfg, (run1, run2), labels, seen, arm=arm,
                                 repeat=1, llm_factory=runner.NullLLM,
                                 results_dir=tmp_path)

        assert len(set(trial["evidence_tables"]["run1"].values())) == 2
        assert len(set(trial["evidence_tables"]["run2"].values())) == 6


def test_every_demo_url_is_on_a_reserved_example_domain():
    """A real capture must never ship under a demo_ name."""
    paths = sorted(FIXTURES.glob("demo_*.json"))
    assert paths

    for path in paths:
        fixture = load_fixture(path)
        urls = list(fixture["extract_responses"])
        urls += [item["url"]
                 for response in fixture["search_responses"].values()
                 for item in response["results"]]
        hosts = {urlparse(url).hostname for url in urls}

        assert hosts and all(host.endswith(".example") for host in hosts), path
