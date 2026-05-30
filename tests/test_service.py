from __future__ import annotations

from types import SimpleNamespace

import pytest

from rag import service
from rag.errors import ConfigurationError


def test_query_returns_stable_response(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeGraph:
        def invoke(self, state):
            assert state["question"] == "refund policy"
            return {
                **state,
                "answer": "Refunds are allowed.",
                "answer_status": "verified",
                "is_grounded": True,
                "need_retrieval": True,
                "web_search_attempts": 1,
            }

    monkeypatch.setattr(service, "build_graph", lambda: FakeGraph())

    result = service.query_knowledge_base("  refund policy  ")

    assert result["answer"] == "Refunds are allowed."
    assert result["answer_status"] == "verified"
    assert result["used_retrieval"] is True
    assert result["used_web"] is True


def test_query_handles_missing_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        service,
        "build_graph",
        lambda: SimpleNamespace(
            invoke=lambda state: (_ for _ in ()).throw(ConfigurationError("missing key"))
        ),
    )

    result = service.query_knowledge_base("question")

    assert result["answer_status"] == "error"
    assert result["answer"] == "missing key"


def test_query_rejects_blank_input() -> None:
    assert service.query_knowledge_base("  ")["answer"] == "Question cannot be empty."


def test_ingestion_rejects_empty_path_list() -> None:
    result = service.ingest_documents([])

    assert result["indexed_chunks"] == 0
    assert result["error"] == "At least one PDF path is required."
