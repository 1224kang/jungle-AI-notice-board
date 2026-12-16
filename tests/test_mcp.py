"""MCP 서버 테스트: tool 연결, 응답 형식, 로그, 오류 종류. 실행: python -m pytest tests/test_mcp.py -q

입력 검증 규칙과 vote_tags 자체는 tests/test_mcp_rules.py가 확인한다.

tool 함수는 @mcp.tool()을 붙여도 평범한 파이썬 함수 그대로라서 직접 불러서 확인할 수 있다.
MCP 규약을 거치는 경로(인자 스키마 검사, is_error)는 Client로 서버에 붙어서 확인한다.
"""
import asyncio
import json
import os
import sqlite3
import sys
from pathlib import Path

import pytest
from mcp import Client, StdioServerParameters

import mcp_server
import rag
from llm import LLMError

ROOT = Path(__file__).resolve().parent.parent


def logs(path):
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute("SELECT * FROM mcp_logs ORDER BY id")]
    finally:
        conn.close()


def call(name, args):
    """Client로 서버에 붙어 tool 하나를 부르고 (is_error, 응답 dict)를 돌려준다(같은 프로세스 안에서 연결)."""
    async def run():
        async with Client(mcp_server.mcp) as client:
            result = await client.call_tool(name, args)
            return result.is_error, json.loads(result.content[0].text)
    return asyncio.run(run())


# ---------- 등록 ----------

def test_four_tools_registered_without_detect_duplicate():
    async def run():
        async with Client(mcp_server.mcp) as client:
            return {t.name: t for t in (await client.list_tools()).tools}
    tools = asyncio.run(run())
    assert set(tools) == {"search_posts", "get_post", "suggest_tags", "summarize_thread"}
    schema = tools["search_posts"].input_schema
    assert schema["required"] == ["query"]
    assert schema["properties"]["k"]["default"] == rag.DEFAULT_K
    assert tools["get_post"].description  # docstring이 tool 설명으로 들어간다


# ---------- get_post + 응답 형식 + 로그 ----------

def test_get_post_ok(mcp_db):
    res = mcp_server.get_post(post_id=9)
    assert res["ok"] is True
    post = res["data"]
    assert post["id"] == 9 and "fork" in post["title"]
    assert post["tags"] == ["os", "프로세스", "c"]
    assert post["comment_count"] == len(post["comments"]) == 1


def test_get_post_not_found(mcp_db):
    res = mcp_server.get_post(post_id=9999)
    assert res == {"ok": False, "error": {"code": "not_found", "message": "9999번 글이 없어.",
                                          "retryable": False}}


def test_not_implemented_maps_to_error_code():
    res = mcp_server.to_error_response(NotImplementedError("x"))
    assert res["ok"] is False and res["error"]["code"] == "not_implemented"


def test_calls_are_logged(mcp_db):
    mcp_server.get_post(post_id=9)
    mcp_server.get_post(post_id=9999)
    rows = logs(mcp_db)
    assert [(r["tool"], r["ok"], r["error_code"]) for r in rows] == [
        ("get_post", 1, None), ("get_post", 0, "not_found")]
    assert json.loads(rows[0]["args"]) == {"post_id": 9}
    assert rows[0]["duration_ms"] >= 0 and rows[0]["created_at"]


def test_long_args_are_truncated_in_log(mcp_db, fake_llm):
    mcp_server.suggest_tags(text="fork " * 200)
    args = json.loads(logs(mcp_db)[-1]["args"])
    assert len(args["text"]) == mcp_server.LOG_ARG_MAX_CHARS + 1  # 잘린 뒤 "…"
    assert args["max_tags"] == rag.MAX_SUGGESTED_TAGS  # 기본값도 기록된다


# ---------- 오류 종류 ----------

def test_llm_error_maps_to_code_and_retryable(mcp_db, monkeypatch):
    def boom(*a, **kw):
        raise LLMError("rate_limit", "요청이 너무 많아.")
    monkeypatch.setattr(rag.llm, "embed", boom)
    res = mcp_server.suggest_tags(text="fork printf")
    assert res["error"] == {"code": "llm_rate_limit", "message": "요청이 너무 많아.", "retryable": True}

    monkeypatch.setattr(rag.llm, "embed", lambda *a, **kw: (_ for _ in ()).throw(LLMError("no_key", "키 없음")))
    assert mcp_server.suggest_tags(text="fork")["error"]["retryable"] is False


def test_unexpected_exception_is_internal_error(mcp_db, monkeypatch):
    def bug(*a, **kw):
        raise KeyError("oops")
    monkeypatch.setattr(mcp_server.db, "get_post", bug)
    res = mcp_server.get_post(post_id=1)
    assert res["error"]["code"] == "internal_error"
    assert "oops" not in res["error"]["message"]  # 내부 내용은 응답에 안 싣는다


# ---------- MCP 규약을 거치는 경로 ----------

def test_schema_error_uses_same_format_and_is_logged(mcp_db):
    is_error, body = call("get_post", {"post_id": "abc"})
    assert is_error is True
    assert body["ok"] is False and body["error"]["code"] == "invalid_input"
    assert "post_id" in body["error"]["message"]
    assert logs(mcp_db)[-1]["error_code"] == "invalid_input"


def test_unknown_tool(mcp_db):
    is_error, body = call("detect_duplicate", {"post_id": 1})
    assert is_error is True and body["error"]["code"] == "unknown_tool"


def test_tool_failure_sets_is_error_and_success_does_not(mcp_db):
    assert call("get_post", {"post_id": 9999})[0] is True
    is_error, body = call("get_post", {"post_id": 9})
    assert is_error is False and body["data"]["id"] == 9


def test_stdio_transport(tmp_path):
    """진짜 stdio: 서버를 자식 프로세스로 띄우고 표준입출력으로 붙는다. LLM은 안 부른다."""
    params = StdioServerParameters(
        command=sys.executable, args=[str(ROOT / "mcp_server.py")], cwd=str(ROOT),
        env={**os.environ, "FORUM_DB": str(tmp_path / "stdio.db")},
    )

    async def run():
        async with Client(params) as client:
            names = {t.name for t in (await client.list_tools()).tools}
            result = await client.call_tool("get_post", {"post_id": 1})
            return names, json.loads(result.content[0].text)

    names, body = asyncio.run(run())
    assert "get_post" in names
    assert body["ok"] is True and body["data"]["id"] == 1


# ---------- search_posts ----------

def test_best_per_post_keeps_highest_chunk():
    hits = [{"post_id": 12, "chunk_index": 1, "score": 0.61},
            {"post_id": 12, "chunk_index": 0, "score": 0.70},
            {"post_id": 31, "chunk_index": 0, "score": 0.65}]
    assert [(h["post_id"], h["chunk_index"]) for h in rag.best_per_post(hits)] == [(12, 0), (31, 0)]


def test_search_posts_is_post_level(mcp_db, fake_llm):
    res = mcp_server.search_posts(query="alarm priority 테스트", k=3)
    data = res["data"]
    ids = [r["post_id"] for r in data["results"]]
    assert len(ids) == len(set(ids)) <= 3
    assert set(ids) == {3, 17, 29}  # alarm-priority 중복 묶음
    scores = [r["score"] for r in data["results"]]
    assert scores == sorted(scores, reverse=True)
    assert all(r["relevant"] == (r["score"] >= rag.MIN_SCORE) for r in data["results"])
    assert data["min_score"] == rag.MIN_SCORE and len(data["results"][0]["snippet"]) <= rag.SNIPPET_CHARS + 1


# ---------- suggest_tags ----------

def test_suggest_tags_uses_one_embed_and_no_generate(mcp_db, fake_llm):
    fake_llm.embed_calls.clear()
    with mcp_server.open_db() as conn:  # 색인을 미리 만들어 두고 질문 쪽 호출만 센다
        rag.sync_index(conn)
    fake_llm.embed_calls.clear()

    res = mcp_server.suggest_tags(text="alarm priority 깨우는 순서")
    assert len(fake_llm.embed_calls) == 1
    assert fake_llm.generate_calls == [] and fake_llm.rewrite_calls == []
    data = res["data"]
    assert {n["post_id"] for n in data["neighbors"]} >= {3, 17}
    assert all(n["score"] >= rag.TAG_MIN_SCORE for n in data["neighbors"])
    assert "pintos" in [s["tag"] for s in data["suggestions"]]


def test_suggest_tags_no_neighbors(mcp_db, fake_llm):
    res = mcp_server.suggest_tags(text="오늘 점심 뭐 먹지")  # 가짜 임베딩 키워드가 없어 영벡터
    assert res["data"] == {"suggestions": [], "neighbors": []}


# ---------- summarize_thread ----------

def test_summarize_thread_caches_until_post_changes(mcp_db, fake_llm):
    fake_llm.answer = "질문: fork 뒤 printf 중복\n답변: stdout 버퍼 [#9]\n남은 문제: 없음"
    first = mcp_server.summarize_thread(post_id=9)["data"]
    assert first["cached"] is False and first["summary"].startswith("질문:")
    prompt, system = fake_llm.generate_calls[-1]
    assert "fork" in prompt and "[게시글]" in prompt and system == mcp_server.summary.SUMMARY_SYSTEM

    second = mcp_server.summarize_thread(post_id=9)["data"]
    assert second["cached"] is True and len(fake_llm.generate_calls) == 1  # LLM 다시 안 부름

    import db
    conn = db.connect(mcp_db)
    db.create_comment(9, "새댓글", "setvbuf로 버퍼를 끄는 방법도 있어요", conn=conn)
    conn.close()
    third = mcp_server.summarize_thread(post_id=9)["data"]
    assert third["cached"] is False and third["comment_count"] == 2
    assert len(fake_llm.generate_calls) == 2


def test_summarize_thread_not_found_does_not_call_llm(mcp_db, fake_llm):
    res = mcp_server.summarize_thread(post_id=9999)
    assert res["error"]["code"] == "not_found" and fake_llm.generate_calls == []
