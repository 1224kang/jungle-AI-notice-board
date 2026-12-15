"""Day 4: 게시판 tool 4개를 MCP 서버로 노출한다. (stdio)

    MCP 클라이언트(Claude Code 등)가 이 파일을 프로세스로 띄우고 stdin/stdout으로 JSON-RPC를 주고받는다.
        tools/list  → services.tools.list_tools()
        tools/call  → services.tools.call_tool()  (검증·오류 코드·로그는 전부 여기서 처리)

    실행 확인
        .venv/bin/python mcp_server.py      (아무것도 안 나오고 입력을 기다리면 정상. Ctrl+C로 종료)

    Claude Code에 연결 (프로젝트 루트에서)
        claude mcp add notice-board -- "$PWD/.venv/bin/python" "$PWD/mcp_server.py"

    주의: stdout은 프로토콜 전용이다. print()를 쓰면 통신이 깨진다. 디버깅은 stderr로.
"""
import json

import anyio
import mcp_types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

import config
from db.database import connect, init_db
from services.embeddings import get_embedder
from services.llm import ask_llm
from services.tools import ToolContext, call_tool, list_tools

conn = connect(config.DATABASE_PATH)
init_db(conn)  # tool_calls 테이블이 없으면 만든다 (기존 데이터는 그대로)
ctx = ToolContext(conn=conn, embedder=get_embedder(), llm=ask_llm)


async def on_list_tools(_rctx, _params) -> types.ListToolsResult:
    return types.ListToolsResult(
        tools=[
            types.Tool(name=t["name"], description=t["description"], input_schema=t["input_schema"])
            for t in list_tools()
        ]
    )


async def on_call_tool(_rctx, params: types.CallToolRequestParams) -> types.CallToolResult:
    res = call_tool(ctx, params.name, params.arguments, run_id="mcp")
    body = res["result"] if res["ok"] else res["error"]
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=json.dumps(body, ensure_ascii=False, default=str))],
        is_error=not res["ok"],  # 실패도 결과로 돌려준다. LLM이 error.code를 읽고 다음 행동을 고른다
    )


server = Server("notice-board", on_list_tools=on_list_tools, on_call_tool=on_call_tool)


async def main() -> None:
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


if __name__ == "__main__":
    anyio.run(main)
