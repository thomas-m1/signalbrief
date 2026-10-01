from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator


class Config(BaseModel):
    """A tracker configuration: what to watch, and what counts as material."""

    name: str
    watchlist: list[str] = Field(default_factory=list)
    lens: str | None = None
    window: str = "week"
    max_results_per_query: int = 10
    extract_top_k: int = 15
    include_domains: list[str] = Field(default_factory=list)
    exclude_domains: list[str] = Field(default_factory=list)
    materiality_floor: float = 0.3
    project_id: str | None = None

    # Overridable so the eval harness can measure model choice rather
    # than assume it. Kimi K2.6 is a reasoning model and spends ~94% of its
    # output tokens on internal reasoning; Qwen3-235B-A22B-Instruct-2507
    # measured 3.5x faster with far fewer output tokens, but quality parity is
    # not yet established. See docs/design.md.
    model: str = "moonshotai/Kimi-K2.6"
    max_concurrency: int = 5

    @property
    def has_lens(self) -> bool:
        return self.lens is not None

    @model_validator(mode="after")
    def require_a_subject(self) -> "Config":
        if not self.watchlist and not self.lens:
            raise ValueError("config needs a watchlist, a lens, or both")
        return self


def load_config(path: str | Path) -> Config:
    data = yaml.safe_load(Path(path).read_text())
    return Config(**data)
