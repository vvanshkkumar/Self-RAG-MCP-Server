"""Shared LangGraph state definition."""

from __future__ import annotations

from typing import Literal, TypedDict

from langchain_core.documents import Document

AnswerStatus = Literal[
    "pending", "verified", "direct_unverified", "unverified", "not_found", "error"
]


class Source(TypedDict, total=False):
    """Citation returned to MCP clients."""

    type: Literal["document", "web"]
    title: str
    page: int
    url: str
    snippet: str


class State(TypedDict, total=False):
    """Values passed between Self-RAG nodes."""

    question: str
    need_retrieval: bool
    docs: list[Document]
    relevant_docs: list[Document]
    context: str
    answer: str
    sources: list[Source]
    is_grounded: bool | None
    answer_status: AnswerStatus
    web_query: str
    web_search_attempts: int
    attempted_web_queries: list[str]


def blank_state(question: str) -> State:
    """Return clean state for one graph invocation."""

    return {
        "question": question,
        "need_retrieval": False,
        "docs": [],
        "relevant_docs": [],
        "context": "",
        "answer": "",
        "sources": [],
        "is_grounded": None,
        "answer_status": "pending",
        "web_query": "",
        "web_search_attempts": 0,
        "attempted_web_queries": [],
    }
