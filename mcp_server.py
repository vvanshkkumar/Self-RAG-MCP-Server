#!/usr/bin/env python3
"""FastMCP entry point for the Self-RAG knowledge base."""

from __future__ import annotations

import argparse
import asyncio
from typing import Any

from fastmcp import FastMCP

from rag.service import (
    get_knowledge_base_info as read_knowledge_base_info,
)
from rag.service import (
    ingest_documents as index_documents,
)
from rag.service import (
    query_knowledge_base as run_knowledge_base_query,
)
from rag.settings import get_settings

mcp = FastMCP(
    name="Self-RAG Knowledge Base",
    instructions=(
        "Use query_knowledge_base for questions. Use ingest_documents to index server-side PDF "
        "paths. Use get_knowledge_base_info to check Qdrant collection status."
    ),
    mask_error_details=True,
)


@mcp.tool()
async def query_knowledge_base(question: str) -> dict[str, Any]:
    """Answer a question using direct generation, indexed PDFs, or bounded web-search fallback."""

    return await asyncio.to_thread(run_knowledge_base_query, question)


@mcp.tool()
async def ingest_documents(file_paths: list[str]) -> dict[str, Any]:
    """Index server-side PDF files in Qdrant Cloud using stable chunk IDs."""

    return await asyncio.to_thread(index_documents, file_paths)


@mcp.tool()
async def get_knowledge_base_info() -> dict[str, Any]:
    """Return Qdrant collection status and indexed chunk count."""

    return await asyncio.to_thread(read_knowledge_base_info)


def build_parser() -> argparse.ArgumentParser:
    """Create CLI options for local and HTTP transports."""

    settings = get_settings()
    parser = argparse.ArgumentParser(description="Run the Self-RAG MCP server.")
    parser.add_argument(
        "--transport",
        choices=("stdio", "http"),
        default="stdio",
        help="Use stdio for desktop clients or http for Streamable HTTP.",
    )
    parser.add_argument("--host", default=settings.mcp_host)
    parser.add_argument("--port", type=int, default=settings.mcp_port)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Start the configured MCP transport."""

    args = build_parser().parse_args(argv)
    try:
        if args.transport == "http":
            mcp.run(transport="http", host=args.host, port=args.port)
        else:
            mcp.run(transport="stdio", show_banner=False)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
