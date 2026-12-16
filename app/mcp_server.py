"""Streamable HTTP MCP 서버. python -m app.mcp_server 로 실행한다."""
import asyncio
import json

import mcp_types as types
from mcp.server.mcpserver import MCPServer

from app.tools import registry


class BoardServer(MCPServer):
    async def list_tools(self) -> list[types.Tool]:
        return [types.Tool(**spec) for spec in registry.list_tools()]

    async def call_tool(self, name, arguments, context=None) -> types.CallToolResult:
        # 동기 DB·Gemini 호출이 MCP 이벤트 루프를 막지 않도록 분리한다.
        result = await asyncio.to_thread(registry.call_tool, name, arguments, source="mcp")
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=json.dumps(result, ensure_ascii=False))],
            structured_content=result,
            is_error=not result["ok"],
        )


mcp = BoardServer(name="jungle-board-mcp", version="0.1.0", instructions="정글 게시판 MCP")

if __name__ == "__main__":
    mcp.run(transport="streamable-http", host="127.0.0.1", port=8001, stateless_http=True)
