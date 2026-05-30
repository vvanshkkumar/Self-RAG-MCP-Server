# Self-RAG MCP Server

A backend-only Model Context Protocol (MCP) server for self-reflective retrieval augmented
generation. It can answer directly, retrieve indexed PDF content from Qdrant Cloud, and use Tavily
web search as a bounded fallback.

## Planned MCP Tools

- `query_knowledge_base`: answer a natural-language question.
- `ingest_documents`: index PDF files into Qdrant Cloud.
- `get_knowledge_base_info`: report collection status and indexed chunk count.

## Stack

- FastMCP for local `stdio` and Streamable HTTP MCP transports.
- LangGraph for the Self-RAG workflow.
- Gemini for chat and embeddings.
- Qdrant Cloud for dense and BM25 hybrid retrieval.
- Tavily for live web-search fallback.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

Add API keys to `.env` before calling external services. The server code is designed to import with
empty keys so configuration problems are reported by tools instead of crashing at startup.

