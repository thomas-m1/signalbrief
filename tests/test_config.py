import pytest

from signalbrief.config import Config, load_config


def test_lens_is_optional():
    cfg = Config(name="t", watchlist=["OpenAI"])
    assert cfg.lens is None
    assert cfg.has_lens is False


def test_lens_present():
    cfg = Config(name="t", watchlist=["OpenAI"], lens="funding")
    assert cfg.has_lens is True


def test_empty_watchlist_allowed_but_degraded():
    # Bare-topic mode: accepted, documented as degraded, not evaluated.
    cfg = Config(name="t", watchlist=[], lens="AI news")
    assert cfg.watchlist == []


def test_rejects_no_subject_at_all():
    with pytest.raises(ValueError):
        Config(name="t", watchlist=[], lens=None)


def test_defaults_match_spec():
    cfg = Config(name="t", watchlist=["OpenAI"])
    assert cfg.window == "week"
    assert cfg.max_results_per_query == 10
    assert cfg.extract_top_k == 15
    assert cfg.materiality_floor == 0.3


def test_model_defaults_to_kimi_but_is_overridable():
    # Overridable so the eval can measure model choice
    # rather than settling it by eyeballing two runs.
    assert Config(name="t", watchlist=["X"]).model == "moonshotai/Kimi-K2.6"
    swapped = Config(name="t", watchlist=["X"],
                     model="Qwen/Qwen3-235B-A22B-Instruct-2507")
    assert swapped.model == "Qwen/Qwen3-235B-A22B-Instruct-2507"


def test_max_concurrency_defaults_to_five():
    assert Config(name="t", watchlist=["X"]).max_concurrency == 5


def test_loads_shipped_configs():
    for path in ("configs/ecosystem.yaml", "configs/due-diligence.yaml",
                 "configs/nba.yaml"):
        cfg = load_config(path)
        assert cfg.name
        assert cfg.watchlist


def test_nba_config_proves_domain_generality():
    # Same code, one config swap, entirely different domain.
    cfg = load_config("configs/nba.yaml")
    assert "injur" in (cfg.lens or "").lower()
