"""Application services used by the MCP tool layer."""

from __future__ import annotations

import logging
from typing import Any

from ingest import ingest_files
from rag.errors import ConfigurationError
from rag.graph import build_graph
from rag.retriever import get_collection_info
from rag.state import blank_state

LOGGER = logging.getLogger("self_rag.service")


def _query_error(message: str) -> dict[str, Any]:
    return {
        "answer": message,
        "sources": [],
        "is_grounded": None,
        "answer_status": "error",
        "used_retrieval": False,
        "used_web": False,
        "web_search_attempts": 0,
    }


def query_knowledge_base(question: str) -> dict[str, Any]:
    """Run the graph and return a stable client response."""

    cleaned_question = question.strip()
    if not cleaned_question:
        return _query_error("Question cannot be empty.")
    try:
        result = build_graph().invoke(blank_state(cleaned_question))
    except ConfigurationError as exc:
        return _query_error(str(exc))
    except Exception as exc:
        LOGGER.exception("Knowledge-base query failed")
        return _query_error(f"Knowledge-base query failed: {exc}")
    return {
        "answer": result.get("answer", ""),
        "sources": result.get("sources", []),
        "is_grounded": result.get("is_grounded"),
        "answer_status": result.get("answer_status", "error"),
        "used_retrieval": result.get("need_retrieval", False),
        "used_web": result.get("web_search_attempts", 0) > 0,
        "web_search_attempts": result.get("web_search_attempts", 0),
    }


def ingest_documents(file_paths: list[str]) -> dict[str, Any]:
    """Index PDFs and return errors as tool-friendly responses."""

    if not file_paths:
        return {
            "indexed_files": 0,
            "indexed_chunks": 0,
            "skipped": [],
            "error": "At least one PDF path is required.",
        }
    try:
        return dict(ingest_files(file_paths))
    except ConfigurationError as exc:
        return {
            "indexed_files": 0,
            "indexed_chunks": 0,
            "skipped": [],
            "error": str(exc),
        }
    except Exception as exc:
        LOGGER.exception("Document ingestion failed")
        return {
            "indexed_files": 0,
            "indexed_chunks": 0,
            "skipped": [],
            "error": f"Document ingestion failed: {exc}",
        }


def get_knowledge_base_info() -> dict[str, Any]:
    """Return Qdrant collection information."""

    return get_collection_info()
