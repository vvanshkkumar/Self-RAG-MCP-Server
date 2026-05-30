from __future__ import annotations

from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

from rag import nodes


class FakeInvoker:
    def __init__(self, value):
        self.value = value

    def invoke(self, messages):
        return self.value


def test_generate_direct_does_not_claim_grounding(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(nodes, "get_llm", lambda: FakeInvoker(SimpleNamespace(content="Hello")))

    result = nodes.generate_direct({"question": "Say hello"})

    assert result == {
        "answer": "Hello",
        "answer_status": "direct_unverified",
        "is_grounded": None,
        "sources": [],
    }


def test_extract_sources_deduplicates_same_document_page() -> None:
    document = Document(
        page_content="Refunds are allowed.",
        metadata={"source": "policy.pdf", "source_path": "/docs/policy.pdf", "page": 3},
    )

    result = nodes.extract_sources({"relevant_docs": [document, document]})

    assert result["sources"] == [
        {
            "type": "document",
            "title": "policy.pdf",
            "page": 3,
            "snippet": "Refunds are allowed.",
        }
    ]


def test_rewrite_query_changes_a_repeated_query(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        nodes,
        "get_query_rewriter",
        lambda: FakeInvoker(SimpleNamespace(query="refund policy")),
    )

    result = nodes.rewrite_query(
        {"question": "What is the refund policy?", "attempted_web_queries": ["refund policy"]}
    )

    assert result["web_query"] == "refund policy additional sources attempt 2"


def test_rewrite_query_uses_question_when_model_returns_blank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        nodes,
        "get_query_rewriter",
        lambda: FakeInvoker(SimpleNamespace(query="  ")),
    )

    result = nodes.rewrite_query({"question": "What is the refund policy?"})

    assert result["web_query"] == "What is the refund policy?"


def test_web_search_wraps_results_and_updates_attempt_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeTavily:
        def search(self, **kwargs):
            return {
                "results": [
                    {"title": "Policy", "url": "https://example.com", "content": "Refund text"}
                ]
            }

    monkeypatch.setattr(nodes, "get_tavily_client", lambda: FakeTavily())

    result = nodes.web_search({"question": "refunds", "web_query": "refund policy"})

    assert result["web_search_attempts"] == 1
    assert result["attempted_web_queries"] == ["refund policy"]
    assert result["docs"][0].metadata["source"] == "web"
