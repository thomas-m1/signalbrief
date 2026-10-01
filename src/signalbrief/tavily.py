from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any, Protocol

from tavily import TavilyClient

from signalbrief import obs
from signalbrief.text import canonicalize_url


class SearchClient(Protocol):
    """The surface the pipeline depends on: search and extract, nothing more."""

    def search(self, query: str, **kwargs: Any) -> dict: ...
    def extract(self, urls: list[str]) -> dict: ...


class LiveTavilyClient:
    """Wraps tavily-python, adding retry with exponential backoff.

    session_id and project_id are sent by the SDK as X-Session-Id and
    X-Project-ID, giving the customer a join key between their Tavily usage
    logs and their own traces.
    """

    def __init__(self, api_key: str, run_id: str,
                 project_id: str | None = None, max_retries: int = 3) -> None:
        kwargs: dict[str, Any] = {
            "api_key": api_key,
            "session_id": run_id,
            "client_name": "signalbrief",
        }
        if project_id:
            kwargs["project_id"] = project_id
        self._client = TavilyClient(**kwargs)
        self._max_retries = max_retries
        self.session_id = run_id

    def _with_retry(self, fn, *args: Any, **kwargs: Any):
        last: Exception | None = None
        for attempt in range(self._max_retries):
            try:
                return fn(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001 - retried, then surfaced
                last = exc
                if attempt == self._max_retries - 1:
                    break
                time.sleep((2 ** attempt) + random.random())
        raise last  # type: ignore[misc]

    def search(self, query: str, **kwargs: Any) -> dict:
        with obs.stage_span(
            "tavily.search",
            **{
                "tavily.endpoint": "/search",
                "tavily.query": query,
                "tavily.topic": kwargs.get("topic", "general"),
                "tavily.search_depth": kwargs.get("search_depth", "basic"),
                "tavily.session_id": self.session_id,
                "tavily.fixture": False,
            },
        ) as span:
            started = time.monotonic()
            # The span wraps the retry, not one attempt. A latency number
            # that excluded backoff would understate exactly the calls worth
            # seeing.
            response = self._with_retry(self._client.search, query, **kwargs)
            obs.set_attrs(span, **{
                "tavily.results_count": len(response.get("results", [])),
                "tavily.latency_ms": int((time.monotonic() - started) * 1000),
            })
            return response

    def extract(self, urls: list[str]) -> dict:
        with obs.stage_span(
            "tavily.extract",
            **{
                "tavily.endpoint": "/extract",
                "tavily.urls_count": len(urls),
                "tavily.session_id": self.session_id,
                "tavily.fixture": False,
            },
        ) as span:
            started = time.monotonic()
            response = self._with_retry(self._client.extract, urls=urls)
            results = response.get("results", [])
            obs.set_attrs(span, **{
                "tavily.results_count": len(results),
                "tavily.chars_returned": sum(
                    len(item.get("raw_content") or item.get("content") or "")
                    for item in results
                ),
                "tavily.latency_ms": int((time.monotonic() - started) * 1000),
            })
            return response


class FixtureTavilyClient:
    """Replays captured responses from disk. No network, no cost.

    Misses are recorded rather than raised: a raised miss would abort an eval
    run partway, whereas a recorded miss lets the run finish and surfaces the
    gap in the metrics where it can be seen.
    """

    def __init__(self, fixture: dict) -> None:
        self._search = fixture.get("search_responses", {})
        self._extract = fixture.get("extract_responses", {})
        # Responses are recorded under the URL Tavily returned; the pipeline
        # requests the URL the search result carried. A redirect or a
        # stripped tracking param makes those differ, and an exact-string
        # lookup then reports "no content returned" for text that is sitting
        # right here. Same canonical form dedup and extract_content key on.
        self._extract_canonical = {
            canonicalize_url(url): payload
            for url, payload in self._extract.items()
        }
        self.planned_queries: list[str] = fixture.get("planned_queries", [])
        self.misses: list[str] = []

    def _extract_payload(self, url: str) -> dict | None:
        exact = self._extract.get(url)
        if exact is not None:
            return exact
        return self._extract_canonical.get(canonicalize_url(url))

    def search(self, query: str, **kwargs: Any) -> dict:
        with obs.stage_span(
            "tavily.search",
            **{
                "tavily.endpoint": "/search",
                "tavily.query": query,
                "tavily.fixture": True,
            },
        ) as span:
            hit = query in self._search
            if not hit:
                self.misses.append(query)
            response = self._search[query] if hit else {"results": []}
            obs.set_attrs(span, **{
                "tavily.miss": not hit,
                "tavily.results_count": len(response.get("results", [])),
            })
            return response

    def extract(self, urls: list[str]) -> dict:
        with obs.stage_span(
            "tavily.extract",
            **{
                "tavily.endpoint": "/extract",
                "tavily.urls_count": len(urls),
                "tavily.fixture": True,
            },
        ) as span:
            results = []
            for url in urls:
                payload = self._extract_payload(url)
                if payload is None:
                    self.misses.append(url)
                    continue
                payload = dict(payload)
                payload.setdefault("url", url)
                results.append(payload)
            obs.set_attrs(span, **{
                "tavily.miss": len(results) < len(urls),
                "tavily.results_count": len(results),
                "tavily.chars_returned": sum(
                    len(item.get("raw_content") or item.get("content") or "")
                    for item in results
                ),
            })
            return {"results": results}


class RecordingTavilyClient:
    """Passes calls through to a live client while accumulating a fixture."""

    def __init__(self, inner: SearchClient) -> None:
        self._inner = inner
        self.recorded: dict[str, Any] = {
            "planned_queries": [],
            "search_responses": {},
            "extract_responses": {},
        }

    def search(self, query: str, **kwargs: Any) -> dict:
        response = self._inner.search(query, **kwargs)
        self.recorded["search_responses"][query] = response
        if query not in self.recorded["planned_queries"]:
            self.recorded["planned_queries"].append(query)
        return response

    def extract(self, urls: list[str]) -> dict:
        response = self._inner.extract(urls)
        for item in response.get("results", []):
            if "url" in item:
                self.recorded["extract_responses"][item["url"]] = item
        return response


def load_fixture(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def save_fixture(path: str | Path, data: dict) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, indent=2, default=str))
