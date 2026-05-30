from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.documents import Document

import ingest
from rag.settings import get_settings


@pytest.fixture(autouse=True)
def clear_settings_cache() -> None:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_prepare_chunks_adds_stable_ids(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pdf = tmp_path / "guide.pdf"
    pdf.write_bytes(b"same file content")
    monkeypatch.setattr(
        ingest,
        "_load_and_split_pdf",
        lambda path: [Document(page_content="hello", metadata={"page": 0})],
    )

    first_chunks, first_ids = ingest._prepare_chunks(pdf.resolve())
    second_chunks, second_ids = ingest._prepare_chunks(pdf.resolve())

    assert first_ids == second_ids
    assert first_chunks[0].metadata["source"] == "guide.pdf"
    assert first_chunks[0].metadata["page"] == 1
    assert first_chunks[0].metadata["chunk_id"] == first_ids[0]
    assert second_chunks[0].metadata["source_path"] == str(pdf.resolve())


def test_ingest_replaces_existing_source_before_upsert(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pdf = tmp_path / "guide.pdf"
    pdf.write_bytes(b"pdf")
    deleted: list[str] = []
    upserts: list[tuple[list[Document], list[str]]] = []
    monkeypatch.setattr(
        ingest,
        "_prepare_chunks",
        lambda path: ([Document(page_content="chunk")], ["stable-id"]),
    )
    monkeypatch.setattr(ingest, "delete_documents_by_source", deleted.append)
    monkeypatch.setattr(
        ingest,
        "upsert_documents",
        lambda documents, ids: upserts.append((documents, ids)) or len(documents),
    )

    result = ingest.ingest_files([str(pdf)])

    assert deleted == [str(pdf.resolve())]
    assert upserts[0][1] == ["stable-id"]
    assert result == {"indexed_files": 1, "indexed_chunks": 1, "skipped": []}


def test_ingest_ignores_duplicate_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pdf = tmp_path / "guide.pdf"
    pdf.write_bytes(b"pdf")
    prepared: list[Path] = []
    monkeypatch.setattr(
        ingest,
        "_prepare_chunks",
        lambda path: prepared.append(path) or ([Document(page_content="chunk")], ["stable-id"]),
    )
    monkeypatch.setattr(ingest, "delete_documents_by_source", lambda path: None)
    monkeypatch.setattr(ingest, "upsert_documents", lambda documents, ids: len(documents))

    result = ingest.ingest_files([str(pdf), str(pdf)])

    assert prepared == [pdf.resolve()]
    assert result["indexed_files"] == 1


def test_ingest_rejects_files_outside_allowed_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    pdf = tmp_path / "outside.pdf"
    pdf.write_bytes(b"pdf")
    monkeypatch.setenv("INGEST_ALLOWED_ROOT", str(allowed))

    result = ingest.ingest_files([str(pdf)])

    assert result["indexed_chunks"] == 0
    assert "outside INGEST_ALLOWED_ROOT" in result["skipped"][0]


def test_expand_paths_reads_nested_pdfs(tmp_path: Path) -> None:
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "one.pdf").write_bytes(b"pdf")
    (nested / "two.PDF").write_bytes(b"pdf")
    (nested / "skip.txt").write_text("text")

    assert ingest.expand_paths([str(tmp_path)]) == [
        str(nested / "one.pdf"),
        str(nested / "two.PDF"),
    ]
