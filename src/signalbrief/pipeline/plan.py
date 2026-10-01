from __future__ import annotations

from pydantic import BaseModel, Field

from signalbrief.config import Config
from signalbrief.llm import LLM

SYSTEM = (
    "You generate web search queries for a news tracker. "
    "Return short, specific queries a news search engine handles well. "
    "Do not include date filters; recency is handled separately."
)


class PlannedQueries(BaseModel):
    queries: list[str] = Field(description="2-3 search queries per entity")


def build_planning_prompt(config: Config) -> str:
    focus = (
        f"Focus on these kinds of events: {config.lens}."
        if config.has_lens
        else "Focus on any newsworthy general business or product event."
    )
    entities = ", ".join(config.watchlist) if config.watchlist else "(no named entities)"
    return (
        f"Entities to track: {entities}\n"
        f"{focus}\n\n"
        f"Generate 2-3 search queries per entity. Return them as a flat list."
    )


def plan_queries(config: Config, llm: LLM | None,
                 frozen: list[str] | None = None) -> list[str]:
    """Generate sub-queries, or return the frozen set for evaluation runs."""
    if frozen is not None:
        return list(frozen)
    assert llm is not None, "llm is required when frozen queries are not supplied"
    result = llm.structured(PlannedQueries, SYSTEM, build_planning_prompt(config))
    return result.queries
