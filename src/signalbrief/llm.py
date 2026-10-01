from __future__ import annotations

import json
import os
import random
import threading
import time
from typing import TypeVar

from langchain_nebius import ChatNebius
from pydantic import BaseModel, ValidationError

from signalbrief import obs

T = TypeVar("T", bound=BaseModel)


class StructuredOutputError(RuntimeError):
    """Raised when the model never returns valid, schema-matching JSON after retrying."""


class TokenCounter:
    """Running token total for one pipeline run.

    Lives on the LLM wrapper so RunMetrics has a single source of truth that
    no individual stage can forget to update.

    Thread-safe: event extraction runs articles concurrently, and
    `+=` is not atomic, so unsynchronised updates would silently under-count
    the tokens the eval harness reports as cost.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.input_tokens = 0
        self.output_tokens = 0

    def add(self, response: object) -> tuple[int, int]:
        """Accumulate, and report what was added.

        The running totals stay the single source of truth for RunMetrics;
        the return value exists so the span for THIS call can carry its own
        usage without a second, divergent read of usage_metadata.
        """
        usage = getattr(response, "usage_metadata", None) or {}
        if not isinstance(usage, dict):
            return 0, 0
        input_tokens = usage.get("input_tokens") or 0
        output_tokens = usage.get("output_tokens") or 0
        with self._lock:
            self.input_tokens += input_tokens
            self.output_tokens += output_tokens
        return input_tokens, output_tokens


def _strip_markdown_fence(text: str) -> str:
    """Strip a ```json ... ``` or ``` ... ``` wrapper if the model added one."""
    text = text.strip()
    if not text.startswith("```"):
        return text
    without_open = text.split("\n", 1)[1] if "\n" in text else ""
    if without_open.rstrip().endswith("```"):
        return without_open.rsplit("```", 1)[0].strip()
    return without_open.strip()


class LLM:
    """Structured output plus token accounting. Deliberately not an agent.

    Callers pass a system and user prompt and receive a validated Pydantic
    model. There is no tool loop, no memory, and no autonomy here by design:
    the pipeline's order is fixed, so there is nothing for a model to
    decide. Kimi K2.6 via Nebius is the default model; see docs/design.md.
    """

    def __init__(self, model: str = "moonshotai/Kimi-K2.6",
                 temperature: float = 0.0, max_retries: int = 3) -> None:
        self.model_name = model
        self._chat = ChatNebius(
            model=model,
            temperature=temperature,
            api_key=os.environ["NEBIUS_API_KEY"],
        )
        self.counter = TokenCounter()
        self._max_retries = max_retries

    def structured(self, schema: type[T], system: str, user: str) -> T:
        """Call the model and validate its output against schema.

        Deliberately does NOT use with_structured_output()/tool-calling.
        Testing found that path fails deterministically -- not intermittently
        -- for certain entity names in the prompt (LangChain, Anthropic, and
        even the ordinary word "Microsoft" all failed 0/5 with finish_reason
        "stop" and no tool call at all; OpenAI and Nebius passed cleanly).
        This is a bug in vLLM's tool-calling grammar for this model/host, not
        a wording problem -- no rephrasing fixed it, but asking for plain
        JSON text and parsing it manually resolved every failing case (20/20
        across the four worst offenders, including inside a realistic nested
        multi-event extraction schema), measured 2026-07-31.

        This supersedes an earlier retry-only fix: retrying a
        deterministically-failing prompt three times still fails three times,
        so retry alone could not have caught this.
        """
        json_system = (
            f"{system}\n\n"
            "Respond with ONLY a single JSON object matching this schema, "
            "and nothing else -- no markdown fences, no commentary.\n"
            f"Schema: {json.dumps(schema.model_json_schema())}"
        )
        messages = [
            {"role": "system", "content": json_system},
            {"role": "user", "content": user},
        ]
        last_error: Exception | None = None

        with obs.stage_span(
            f"chat {self.model_name}",
            **{
                obs.GEN_AI_OPERATION_NAME: "chat",
                obs.GEN_AI_PROVIDER_NAME: "nebius",
                obs.GEN_AI_REQUEST_MODEL: self.model_name,
                "signalbrief.schema": schema.__name__,
            },
        ) as span:
            for attempt in range(self._max_retries):
                obs.set_attrs(span, **{"signalbrief.attempts": attempt + 1})
                try:
                    response = self._chat.invoke(messages)
                except Exception as exc:  # noqa: BLE001 - retried, then surfaced
                    last_error = exc
                    span.add_event("retry", {"attempt": attempt + 1,
                                             "error": str(exc)[:200]})
                    if attempt < self._max_retries - 1:
                        time.sleep((2 ** attempt) * 0.5 + random.random() * 0.5)
                    continue

                input_tokens, output_tokens = self.counter.add(response)
                text = _strip_markdown_fence(response.content or "")
                try:
                    result = schema.model_validate_json(text)
                except (ValidationError, json.JSONDecodeError) as exc:
                    last_error = exc
                    span.add_event("retry", {"attempt": attempt + 1,
                                             "error": str(exc)[:200]})
                    continue

                obs.set_attrs(span, **{
                    obs.GEN_AI_USAGE_INPUT_TOKENS: input_tokens,
                    obs.GEN_AI_USAGE_OUTPUT_TOKENS: output_tokens,
                    obs.GEN_AI_RESPONSE_MODEL: self.model_name,
                })
                return result

            # No explicit set_status/record_exception here: the span context
            # manager already does both automatically when an exception
            # propagates past it (start_as_current_span's default
            # record_exception=True, set_status_on_exception=True) -- calling
            # them again here would double the "exception" event.
            if last_error is not None:
                raise last_error
            raise StructuredOutputError(
                f"{schema.__name__}: model returned no valid JSON after "
                f"{self._max_retries} attempts"
            )
