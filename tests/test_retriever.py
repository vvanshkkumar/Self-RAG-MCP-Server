from __future__ import annotations

import pytest

from rag import retriever
from rag.settings import get_settings


@pytest.fixture(autouse=True)
def clear_caches() -> None:
    get_settings.cache_clear()
    retriever.get_qdrant_client.cache_clear()
    yield
    get_settings.cache_clear()
    retriever.get_qdrant_client.cache_clear()


def test_collection_info_reports_missing_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("QDRANT_URL", raising=False)
    monkeypatch.delenv("QDRANT_API_KEY", raising=False)

    result = retriever.get_collection_info()

    assert result["status"] == "configuration_error"
    assert result["points_count"] == 0


def test_collection_info_reports_missing_collection(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeClient:
        def collection_exists(self, name: str) -> bool:
            return False

    monkeypatch.setenv("QDRANT_URL", "https://example.qdrant.io")
    monkeypatch.setenv("QDRANT_API_KEY", "secret")
    monkeypatch.setattr(retriever, "get_qdrant_client", lambda: FakeClient())

    result = retriever.get_collection_info()

    assert result == {
        "name": "self_rag_documents_v1",
        "points_count": 0,
        "status": "not_created",
    }

