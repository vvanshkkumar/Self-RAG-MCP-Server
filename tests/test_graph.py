from __future__ import annotations

import pytest
from langgraph.graph import END

from rag.graph import (
    build_graph,
    route_after_decide,
    route_after_hallucination,
    route_after_relevance,
)
from rag.settings import get_settings


@pytest.fixture(autouse=True)
def clear_caches() -> None:
    get_settings.cache_clear()
    build_graph.cache_clear()
    yield
    get_settings.cache_clear()
    build_graph.cache_clear()


def test_route_after_decide_selects_direct_answer() -> None:
    assert route_after_decide({"need_retrieval": False}) == "generate_direct"


def test_route_after_relevance_stops_at_retry_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAX_WEB_ATTEMPTS", "2")

    assert route_after_relevance({"relevant_docs": [], "web_search_attempts": 2}) == (
        "no_docs_fallback"
    )


def test_route_after_hallucination_retries_when_possible() -> None:
    assert route_after_hallucination({"is_grounded": False, "web_search_attempts": 0}) == (
        "rewrite_query"
    )


def test_route_after_hallucination_returns_grounded_answer() -> None:
    assert route_after_hallucination({"is_grounded": True, "web_search_attempts": 0}) == END


def test_graph_compiles_without_api_keys() -> None:
    assert build_graph() is not None

