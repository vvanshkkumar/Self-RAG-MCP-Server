from __future__ import annotations

import asyncio

from fastmcp import Client

import mcp_server


def test_mcp_server_lists_three_tools() -> None:
    async def list_tool_names() -> set[str]:
        async with Client(mcp_server.mcp) as client:
            return {tool.name for tool in await client.list_tools()}

    assert asyncio.run(list_tool_names()) == {
        "query_knowledge_base",
        "ingest_documents",
        "get_knowledge_base_info",
    }


def test_mcp_status_tool_returns_configuration_error_without_keys() -> None:
    async def call_status_tool():
        async with Client(mcp_server.mcp) as client:
            return await client.call_tool("get_knowledge_base_info")

    result = asyncio.run(call_status_tool())

    assert result.data["status"] == "configuration_error"


def test_http_is_localhost_by_default() -> None:
    args = mcp_server.build_parser().parse_args(["--transport", "http"])

    assert args.host == "127.0.0.1"
    assert args.port == 8000


def test_main_handles_keyboard_interrupt(monkeypatch) -> None:
    monkeypatch.setattr(
        mcp_server.mcp,
        "run",
        lambda **kwargs: (_ for _ in ()).throw(KeyboardInterrupt),
    )

    assert mcp_server.main([]) == 0
