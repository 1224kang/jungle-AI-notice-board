import asyncio
import json
import os
import unittest
from unittest.mock import patch

# 설정 로딩만 허용하고 DB와 외부 API는 호출하지 않는다.
with patch.dict(os.environ, DATABASE_URL="postgresql+psycopg://localhost/test", GEMINI_API_KEY=""):
    from app.agent import agent
    from app.agent.tools import TOOLS_BY_TYPE, declarations_for
    from app.mcp_server import mcp
    from app.rag.chunk import RagChunk
    from app.tools import board, registry


class RegistryTests(unittest.TestCase):
    def test_schema_sharing(self):
        schemas = {t.name: t.input_schema for t in asyncio.run(mcp.list_tools())}
        self.assertEqual(set(schemas), set(registry.TOOLS))
        self.assertEqual(len(schemas), 5)
        for names in TOOLS_BY_TYPE.values():
            declarations = declarations_for(names)
            self.assertCountEqual([d["name"] for d in declarations], names)
            for d in declarations:
                schema = schemas[d["name"]]
                params = d["parameters"]
                self.assertEqual(schema.get("required"), params.get("required"))
                self.assertEqual(schema["properties"].keys(), params["properties"].keys())

    def check_both(self, name, args):
        result = registry.call_tool(name, args, source="agent")
        response = asyncio.run(mcp.call_tool(name, args))
        self.assertEqual(response.is_error, not result["ok"])
        self.assertEqual(response.structured_content, result)
        self.assertEqual(json.loads(response.content[0].text), result)
        return result

    def test_bad_arguments_do_not_reach_db(self):
        with patch.object(board, "SessionLocal") as session:
            for name, args in [
                ("get_post_comments", {"post_id": v}) for v in (True, "1", -1, 0, 2**31)
            ] + [
                ("search_posts", {"query": "  "}),
                ("detect_duplicate", {"title": "missing body"}),
                ("suggest_tags", {"title": "", "body": " "}),
                ("get_active_posts", {"limit": 6}),
                ("get_active_posts", {"days": 0}),
                ("get_active_posts", {"extra": 3}),
            ]:
                with self.subTest(name=name, args=args):
                    self.assertEqual(self.check_both(name, args)["error"]["code"], "INVALID_INPUT")
            session.assert_not_called()

    def test_unknown_and_disallowed(self):
        self.assertEqual(self.check_both("unknown", {})["error"]["code"], "UNKNOWN_TOOL")
        denied = registry.call_tool("get_active_posts", {}, source="agent", allowed=[])
        self.assertEqual(denied["error"]["code"], "TOOL_NOT_ALLOWED")

    def test_defaults(self):
        with patch.object(board, "SessionLocal") as session:
            db = session.return_value.__enter__.return_value
            db.execute.return_value = []
            self.assertEqual(self.check_both("get_active_posts", {}), {"ok": True, "data": {"posts": [], "days": 7}})
            self.assertEqual(registry.ActiveArgs().limit, 3)

    def test_errors(self):
        with patch.object(board, "SessionLocal") as session:
            session.return_value.__enter__.return_value.get.return_value = None
            result = self.check_both("get_post_comments", {"post_id": 999})
            self.assertEqual(result["error"]["code"], "POST_NOT_FOUND")
            with patch.object(board, "load_index", return_value=[]):
                self.assertEqual(self.check_both("search_posts", {"query": "자료"})["error"]["code"], "EMPTY_INDEX")
            session.side_effect = RuntimeError("private details")
            with self.assertLogs("app.tools.registry", level="ERROR"):
                result = self.check_both("get_active_posts", {})
            self.assertEqual(result["error"]["code"], "INTERNAL_ERROR")
            self.assertNotIn("private details", str(result))

    def test_search_deduplicates_posts_and_agent_uses_only_real_ids(self):
        index = [(RagChunk(7, "제목", "다른 글 [#999]", 0), [0.95]), (RagChunk(7, "제목", "두 번째", 1), [0.8])]
        with (
            patch.object(board, "SessionLocal"),
            patch.object(board, "load_index", return_value=index),
            patch("app.rag.rewrite.embed_query", return_value=[1]),
            patch.object(agent, "save_run"),
            patch.object(agent, "call_gemini", side_effect=[
                [{"functionCall": {"name": "search_posts", "args": {"query": "자료"}, "id": "a"}}],
                [{"text": "답변 [#7]"}],
            ]) as gemini,
        ):
            result = agent.run_agent("자료", request_type="board_qa")
            self.assertEqual(result.seen_post_ids, {7})
            response = gemini.call_args.args[0][-1]["parts"][0]["functionResponse"]
            self.assertEqual(response["id"], "a")
            self.assertEqual(len(response["response"]["data"]["posts"]), 1)

    def test_draft_tools(self):
        candidate = {"id": 1, "title": "태그"}
        with patch.object(board, "_related", return_value=[candidate]), patch.object(board, "SessionLocal") as session:
            session.return_value.__enter__.return_value.scalars.return_value = []
            for name in ("detect_duplicate", "suggest_tags"):
                result = self.check_both(name, {"title": "", "body": "본문"})
                self.assertEqual(result["data"]["posts"][0]["id"], 1)
