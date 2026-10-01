from signalbrief.config import Config
from signalbrief.pipeline.plan import build_planning_prompt, plan_queries


def test_frozen_queries_bypass_the_model():
    cfg = Config(name="t", watchlist=["OpenAI"], lens="funding")
    # llm=None proves no model call happens on the frozen path.
    assert plan_queries(cfg, llm=None, frozen=["a", "b"]) == ["a", "b"]


def test_frozen_empty_list_is_still_a_bypass_not_a_fallthrough():
    cfg = Config(name="t", watchlist=["OpenAI"])
    assert plan_queries(cfg, llm=None, frozen=[]) == []


def test_prompt_mentions_lens_when_set():
    cfg = Config(name="t", watchlist=["OpenAI"], lens="funding and launches")
    assert "funding and launches" in build_planning_prompt(cfg)


def test_prompt_falls_back_to_general_news_without_lens():
    cfg = Config(name="t", watchlist=["OpenAI"])
    prompt = build_planning_prompt(cfg)
    assert "newsworthy" in prompt.lower()
    assert "None" not in prompt


def test_prompt_lists_every_entity():
    cfg = Config(name="t", watchlist=["OpenAI", "Anthropic", "Nebius"])
    prompt = build_planning_prompt(cfg)
    for entity in ("OpenAI", "Anthropic", "Nebius"):
        assert entity in prompt


def test_prompt_handles_bare_topic_with_no_entities():
    # Lens-only mode: accepted, must not crash prompt-building.
    cfg = Config(name="t", watchlist=[], lens="AI news")
    prompt = build_planning_prompt(cfg)
    assert "AI news" in prompt
