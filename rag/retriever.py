"""Lazy Qdrant Cloud hybrid retriever setup."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import Any

from langchain_core.documents import Document

from rag.errors import ConfigurationError
from rag.settings import get_settings

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"


@lru_cache(maxsize=1)
def get_dense_embeddings() -> Any:
    """Create the Gemini embedding client only when retrieval is used."""

    settings = get_settings()
    settings.require_google()
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    return GoogleGenerativeAIEmbeddings(
        model=settings.gemini_embedding_model,
        output_dimensionality=settings.gemini_embedding_dimensions,
    )


@lru_cache(maxsize=1)
def get_sparse_embeddings() -> Any:
    """Create the local BM25 sparse encoder only when retrieval is used."""

    from langchain_qdrant import FastEmbedSparse

    return FastEmbedSparse(model_name="Qdrant/bm25")


@lru_cache(maxsize=1)
def get_qdrant_client() -> Any:
    """Create the Qdrant client only after its configuration is validated."""

    settings = get_settings()
    settings.require_qdrant()
    from qdrant_client import QdrantClient

    return QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        timeout=30,
    )


def ensure_collection() -> bool:
    """Create the configured hybrid collection if it does not exist.

    Returns True when a new collection was created.
    """

    settings = get_settings()
    client = get_qdrant_client()
    if client.collection_exists(settings.qdrant_collection):
        return False

    from qdrant_client import models

    client.create_collection(
        collection_name=settings.qdrant_collection,
        vectors_config={
            DENSE_VECTOR_NAME: models.VectorParams(
                size=settings.gemini_embedding_dimensions,
                distance=models.Distance.COSINE,
            )
        },
        sparse_vectors_config={
            SPARSE_VECTOR_NAME: models.SparseVectorParams(
                index=models.SparseIndexParams(on_disk=False)
            )
        },
    )
    return True


def get_vector_store() -> Any:
    """Return a Qdrant vector store configured for hybrid retrieval."""

    ensure_collection()
    settings = get_settings()
    from langchain_qdrant import QdrantVectorStore, RetrievalMode

    return QdrantVectorStore(
        client=get_qdrant_client(),
        collection_name=settings.qdrant_collection,
        embedding=get_dense_embeddings(),
        sparse_embedding=get_sparse_embeddings(),
        retrieval_mode=RetrievalMode.HYBRID,
        vector_name=DENSE_VECTOR_NAME,
        sparse_vector_name=SPARSE_VECTOR_NAME,
    )


def get_retriever(k: int | None = None) -> Any:
    """Return a top-k LangChain hybrid retriever."""

    search_limit = k or get_settings().retrieval_top_k
    return get_vector_store().as_retriever(search_kwargs={"k": search_limit})


def upsert_documents(documents: Sequence[Document], ids: Sequence[str]) -> int:
    """Embed and upsert documents using stable IDs."""

    if len(documents) != len(ids):
        raise ValueError("documents and ids must have the same length.")
    if not documents:
        return 0
    get_vector_store().add_documents(documents=list(documents), ids=list(ids))
    return len(documents)


def delete_documents_by_source(source_path: str) -> None:
    """Remove indexed chunks for one source path before replacing them."""

    ensure_collection()
    settings = get_settings()
    from qdrant_client import models

    get_qdrant_client().delete(
        collection_name=settings.qdrant_collection,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="metadata.source_path",
                        match=models.MatchValue(value=source_path),
                    )
                ]
            )
        ),
        wait=True,
    )


def get_collection_info() -> dict[str, Any]:
    """Return collection information without crashing the MCP server."""

    settings = get_settings()
    try:
        client = get_qdrant_client()
        if not client.collection_exists(settings.qdrant_collection):
            return {
                "name": settings.qdrant_collection,
                "points_count": 0,
                "status": "not_created",
            }
        info = client.get_collection(settings.qdrant_collection)
        return {
            "name": settings.qdrant_collection,
            "points_count": info.points_count or 0,
            "status": str(info.status).removeprefix("CollectionStatus."),
        }
    except ConfigurationError as exc:
        return {
            "name": settings.qdrant_collection,
            "points_count": 0,
            "status": "configuration_error",
            "error": str(exc),
        }
    except Exception as exc:  # External API errors should be tool responses.
        return {
            "name": settings.qdrant_collection,
            "points_count": 0,
            "status": "unavailable",
            "error": str(exc),
        }
