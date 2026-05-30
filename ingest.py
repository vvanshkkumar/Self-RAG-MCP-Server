#!/usr/bin/env python3
"""PDF ingestion for the Self-RAG knowledge base."""

from __future__ import annotations

import argparse
import glob
import hashlib
import logging
import sys
import uuid
from collections.abc import Iterable
from pathlib import Path
from typing import TypedDict

from langchain_core.documents import Document

from rag.retriever import delete_documents_by_source, upsert_documents
from rag.settings import get_settings

LOGGER = logging.getLogger("self_rag.ingest")


class IngestResult(TypedDict):
    """Structured result returned by CLI and MCP ingestion."""

    indexed_files: int
    indexed_chunks: int
    skipped: list[str]


def _is_allowed(path: Path) -> bool:
    allowed_root = get_settings().ingest_allowed_root
    return allowed_root is None or path.is_relative_to(allowed_root)


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for block in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_and_split_pdf(path: Path) -> list[Document]:
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    settings = get_settings()
    pages = PyPDFLoader(str(path)).load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(pages)


def _prepare_chunks(path: Path) -> tuple[list[Document], list[str]]:
    digest = _file_digest(path)
    chunks = _load_and_split_pdf(path)
    ids: list[str] = []
    for chunk_index, chunk in enumerate(chunks):
        source_path = str(path)
        page_number = int(chunk.metadata.get("page", 0)) + 1
        chunk_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_path}:{digest}:{chunk_index}"))
        chunk.metadata.update(
            {
                "source": path.name,
                "source_path": source_path,
                "page": page_number,
                "chunk_index": chunk_index,
                "file_sha256": digest,
                "chunk_id": chunk_id,
            }
        )
        ids.append(chunk_id)
    return chunks, ids


def ingest_files(file_paths: Iterable[str]) -> IngestResult:
    """Load, split, and idempotently upsert PDF files."""

    all_chunks: list[Document] = []
    all_ids: list[str] = []
    source_paths: list[str] = []
    skipped: list[str] = []
    seen_paths: set[Path] = set()

    for raw_path in file_paths:
        path = Path(raw_path).expanduser().resolve()
        if path in seen_paths:
            continue
        seen_paths.add(path)
        if not path.exists():
            skipped.append(f"{raw_path} (file not found)")
            continue
        if not path.is_file() or path.suffix.lower() != ".pdf":
            skipped.append(f"{raw_path} (not a PDF file)")
            continue
        if not _is_allowed(path):
            skipped.append(f"{raw_path} (outside INGEST_ALLOWED_ROOT)")
            continue
        try:
            chunks, ids = _prepare_chunks(path)
        except Exception as exc:
            skipped.append(f"{raw_path} ({exc})")
            continue
        if not chunks:
            skipped.append(f"{raw_path} (no text chunks found)")
            continue
        all_chunks.extend(chunks)
        all_ids.extend(ids)
        source_paths.append(str(path))
        LOGGER.info("%s: prepared %s chunks", path.name, len(chunks))

    if not all_chunks:
        return {"indexed_files": 0, "indexed_chunks": 0, "skipped": skipped}

    for source_path in source_paths:
        delete_documents_by_source(source_path)
    indexed_chunks = upsert_documents(all_chunks, all_ids)
    return {
        "indexed_files": len(source_paths),
        "indexed_chunks": indexed_chunks,
        "skipped": skipped,
    }


def expand_paths(values: Iterable[str]) -> list[str]:
    """Expand CLI folders and glob expressions into PDF file paths."""

    expanded: list[str] = []
    for value in values:
        path = Path(value).expanduser()
        if path.is_dir():
            expanded.extend(str(candidate) for candidate in path.rglob("*.pdf"))
            expanded.extend(str(candidate) for candidate in path.rglob("*.PDF"))
        else:
            matches = glob.glob(str(path))
            expanded.extend(matches or [str(path)])
    return sorted(set(expanded))


def main(argv: list[str] | None = None) -> int:
    """Run ingestion from the command line."""

    parser = argparse.ArgumentParser(description="Index PDF documents in Qdrant Cloud.")
    parser.add_argument("paths", nargs="+", help="PDF files, folders, or glob expressions.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    result = ingest_files(expand_paths(args.paths))
    print(result)
    return 0 if result["indexed_chunks"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
