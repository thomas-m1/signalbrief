"""What git is allowed to see.

Captured corpora hold third-party article text and must never be committed
(evals/README.md); runtime state and briefs are per-machine output. `--no-index`
checks the ignore rules themselves, so a file that happens to be tracked
already cannot mask a missing rule.
"""
import subprocess
from pathlib import Path

import pytest


def _in_git_checkout() -> bool:
    """True when the working directory is the root of a git work tree.

    Root, not merely inside one: a tarball unpacked in a subdirectory of some
    other repository would otherwise be judged by that repository's rules.
    """
    try:
        result = subprocess.run(["git", "rev-parse", "--show-toplevel"],
                                capture_output=True, text=True)
    except FileNotFoundError:
        return False
    return (result.returncode == 0
            and Path(result.stdout.strip()).resolve() == Path.cwd().resolve())


# A source tarball or zip download has no .git, and `git check-ignore` cannot
# answer without one; the ignore rules are checked wherever a checkout exists.
pytestmark = pytest.mark.skipif(
    not _in_git_checkout(), reason="needs a git checkout")

IGNORED = [
    ".env",
    ".claude/CLAUDE.md",
    "evals/fixtures/ecosystem_capture.json",
    "evals/fixtures/acme_run1.json",
    "evals/labels/text/0123456789ab.md",
    "evals/results/demo/treatment-1.json",
    ".signalbrief_state/acme.json",
    "briefs/2026-01-01-acme.md",
    "docs/superpowers/plans/2026-01-01-example.md",
    "dist/signalbrief-0.1.0.tar.gz",
]

KEPT = [
    "evals/fixtures/demo_capture.json",
    "evals/fixtures/demo_run2.json",
    "evals/results/ecosystem/RESULTS.md",
    "evals/labels/acme_events.yaml",
    "examples/briefs/2026-07-31-ecosystem.md",
]


def _ignored(path: str) -> bool:
    result = subprocess.run(["git", "check-ignore", "-q", "--no-index", path])
    assert result.returncode in (0, 1), f"git check-ignore failed on {path}"
    return result.returncode == 0


@pytest.mark.parametrize("path", IGNORED)
def test_path_is_gitignored(path):
    assert _ignored(path)


@pytest.mark.parametrize("path", KEPT)
def test_path_is_not_gitignored(path):
    assert not _ignored(path)


def test_a_tree_unpacked_inside_another_repo_is_not_a_checkout(tmp_path, monkeypatch):
    """A tarball unpacked inside a monorepo is inside *a* work tree but is not
    a checkout of this project, and check-ignore would judge it by the outer
    repo's rules."""
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    unpacked = tmp_path / "signalbrief"
    unpacked.mkdir()
    monkeypatch.chdir(unpacked)

    assert not _in_git_checkout()


def test_the_root_of_a_repository_is_a_checkout(tmp_path, monkeypatch):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    monkeypatch.chdir(tmp_path)

    assert _in_git_checkout()
