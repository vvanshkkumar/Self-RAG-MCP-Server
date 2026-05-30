"""LangGraph construction and routing for the Self-RAG workflow."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from langgraph.graph import END, START, StateGraph

from rag.nodes import (
    decide_retrieval,
    extract_sources,
    generate_direct,
    generate_from_context,
    grade_hallucination,
    is_relevant,
    no_docs_fallback,
    retrieve,
    rewrite_query,
    web_search,
)
from rag.settings import get_settings
from rag.state import State


def route_after_decide(state: State) -> Literal["generate_direct", "retrieve"]:
    """Choose the direct or RAG path."""

    return "retrieve" if state["need_retrieval"] else "generate_direct"


def route_after_relevance(
    state: State,
) -> Literal["extract_sources", "rewrite_query", "no_docs_fallback"]:
    """Continue with useful docs, try web search, or return a fallback."""

    if state.get("relevant_docs"):
        return "extract_sources"
    if state.get("web_search_attempts", 0) >= get_settings().max_web_attempts:
        return "no_docs_fallback"
    return "rewrite_query"


def route_after_hallucination(state: State) -> Literal["__end__", "rewrite_query"]:
    """Return a verified answer or retry with web evidence when possible."""

    if state.get("is_grounded"):
        return "__end__"
    if state.get("web_search_attempts", 0) >= get_settings().max_web_attempts:
        return "__end__"
    return "rewrite_query"


@lru_cache(maxsize=1)
def build_graph():
    """Build and cache the compiled Self-RAG graph."""

    graph = StateGraph(State)
    graph.add_node("decide_retrieval", decide_retrieval)
    graph.add_node("generate_direct", generate_direct)
    graph.add_node("retrieve", retrieve)
    graph.add_node("is_relevant", is_relevant)
    graph.add_node("extract_sources", extract_sources)
    graph.add_node("generate_from_context", generate_from_context)
    graph.add_node("grade_hallucination", grade_hallucination)
    graph.add_node("rewrite_query", rewrite_query)
    graph.add_node("web_search", web_search)
    graph.add_node("no_docs_fallback", no_docs_fallback)

    graph.add_edge(START, "decide_retrieval")
    graph.add_conditional_edges("decide_retrieval", route_after_decide)
    graph.add_edge("generate_direct", END)
    graph.add_edge("retrieve", "is_relevant")
    graph.add_conditional_edges("is_relevant", route_after_relevance)
    graph.add_edge("extract_sources", "generate_from_context")
    graph.add_edge("generate_from_context", "grade_hallucination")
    graph.add_conditional_edges(
        "grade_hallucination",
        route_after_hallucination,
        {END: END, "rewrite_query": "rewrite_query"},
    )
    graph.add_edge("rewrite_query", "web_search")
    graph.add_edge("web_search", "is_relevant")
    graph.add_edge("no_docs_fallback", END)
    return graph.compile()
