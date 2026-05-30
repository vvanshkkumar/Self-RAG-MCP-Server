"""Environment-backed project settings."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

from rag.errors import ConfigurationError

load_dotenv()


def _read_int(name: str, default: int) -> int:
    raw_value = os.getenv(name, str(default))
    try:
        return int(raw_value)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be an integer.") from exc


@dataclass(frozen=True)
class Settings:
    """Runtime values loaded from environment variables."""

    google_api_key: str
    gemini_chat_model: str
    gemini_embedding_model: str
    gemini_embedding_dimensions: int
    qdrant_url: str
    qdrant_api_key: str
    qdrant_collection: str
    tavily_api_key: str
    retrieval_top_k: int
    max_web_attempts: int
    chunk_size: int
    chunk_overlap: int
    ingest_allowed_root: Path | None
    mcp_host: str
    mcp_port: int

    def require_google(self) -> None:
        if not self.google_api_key:
            raise ConfigurationError("GOOGLE_API_KEY is required for Gemini requests.")

    def require_qdrant(self) -> None:
        missing = [
            name
            for name, value in (
                ("QDRANT_URL", self.qdrant_url),
                ("QDRANT_API_KEY", self.qdrant_api_key),
            )
            if not value
        ]
        if missing:
            raise ConfigurationError(f"{', '.join(missing)} must be set for Qdrant Cloud.")

    def require_tavily(self) -> None:
        if not self.tavily_api_key:
            raise ConfigurationError("TAVILY_API_KEY is required for web search fallback.")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load settings once per process."""

    allowed_root = os.getenv("INGEST_ALLOWED_ROOT", "").strip()
    settings = Settings(
        google_api_key=os.getenv("GOOGLE_API_KEY", "").strip(),
        gemini_chat_model=os.getenv("GEMINI_CHAT_MODEL", "gemini-2.5-flash").strip(),
        gemini_embedding_model=os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001").strip(),
        gemini_embedding_dimensions=_read_int("GEMINI_EMBEDDING_DIMENSIONS", 768),
        qdrant_url=os.getenv("QDRANT_URL", "").strip(),
        qdrant_api_key=os.getenv("QDRANT_API_KEY", "").strip(),
        qdrant_collection=os.getenv("QDRANT_COLLECTION", "self_rag_documents_v1").strip(),
        tavily_api_key=os.getenv("TAVILY_API_KEY", "").strip(),
        retrieval_top_k=_read_int("RETRIEVAL_TOP_K", 6),
        max_web_attempts=_read_int("MAX_WEB_ATTEMPTS", 2),
        chunk_size=_read_int("CHUNK_SIZE", 800),
        chunk_overlap=_read_int("CHUNK_OVERLAP", 150),
        ingest_allowed_root=Path(allowed_root).expanduser().resolve() if allowed_root else None,
        mcp_host=os.getenv("MCP_HOST", "127.0.0.1").strip(),
        mcp_port=_read_int("MCP_PORT", 8000),
    )
    if settings.chunk_overlap >= settings.chunk_size:
        raise ConfigurationError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")
    if settings.retrieval_top_k < 1:
        raise ConfigurationError("RETRIEVAL_TOP_K must be at least 1.")
    if settings.max_web_attempts < 0:
        raise ConfigurationError("MAX_WEB_ATTEMPTS cannot be negative.")
    return settings

