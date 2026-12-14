"""Agent 테스트. 실행: python -m pytest tests/test_agent.py -q

진짜 Gemini는 부르지 않는다. Agent가 쓰는 두 함수(llm.generate_json = 분류·점검, llm.chat_step = tool 루프)를
ScriptedLLM으로 바꿔서 "모델이 이렇게 답한다면 Agent는 이렇게 움직여야 한다"를 확인한다.
tool은 진짜 MCP 서버(같은 프로세스 Client)를 거친다. 그 안의 임베딩·요약은 conftest의 fake_llm이 맡는다.
"""
import sqlite3

import pytest

import agent
import llm
from app import create_app


class ScriptedLLM:
    """대본대로 답하는 가짜 모델.

    intent : classify가 돌려줄 유형
    script : chat_step이 차례로 돌려줄 턴. ("call", [(tool, args), ...]) 또는 ("text", "답")
    chat_calls: chat_step이 받은 (mode, 보여 준 tool 이름들, 스키마 있었나, history 길이) 기록
    """

    def __init__(self, intent="qa", script=(), check_json=None):
        self.intent = intent
        self.script = list(script)
        self.check_json = check_json
        self.classify_calls = 0
        self.chat_calls = []
        self.histories = []

    def generate_json(self, prompt, schema, system=None, temperature=0):
        self.classify_calls += 1
        return {"intent": self.intent, "reason": "테스트 분류"}

    def chat_step(self, history, system=None, tools=(), mode="AUTO", response_schema=None, temperature=0.2):
        self.chat_calls.append({"mode": mode, "tools": sorted(t["name"] for t in tools),
                                "schema": response_schema is not None})
        self.histories.append(list(history))
        kind, value = self.script.pop(0)
        if kind == "call":
            calls = [{"id": f"c{i}", "name": n, "args": a} for i, (n, a) in enumerate(value)]
            return llm.ToolTurn(calls, None, raw={"model_turn": value})
        return llm.ToolTurn([], value, raw={"model_text": value})


@pytest.fixture
def run(tmp_path, fake_llm, monkeypatch):
    """임시 DB로 앱을 만들고(= MCP 서버도 그 DB를 봄) agent.run_agent를 부르는 함수를 돌려준다."""
    app = create_app(database=str(tmp_path / "agent.db"))

    def _run(scripted, message="질문", **kwargs):
        monkeypatch.setattr(agent.llm, "generate_json", scripted.generate_json)
        monkeypatch.setattr(agent.llm, "chat_step", scripted.chat_step)
        with app.app_context():
            from db import get_db
            return agent.run_agent(get_db(), message, **kwargs)

    _run.app = app
    _run.db_path = str(tmp_path / "agent.db")
    return _run


def runs_in(path):
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute("SELECT * FROM agent_runs ORDER BY id")]
    finally:
        conn.close()


# ---------- 분류와 tool 범위 ----------

def test_unsupported_answers_without_tools_or_loop(run):
    s = ScriptedLLM(intent="unsupported")
    res = run(s, "글 삭제해 줘")
    assert res["intent"] == "unsupported" and res["status"] == "unsupported"
    assert s.chat_calls == [] and res["tools_used"] == []  # 루프를 돌지 않는다(요청 절약)
    assert "할 수 있어" in res["answer"]


def test_summarize_flow_and_tool_scope(run):
    s = ScriptedLLM(intent="summarize", script=[
        ("call", [("summarize_thread", {"post_id": 6})]),
        ("text", "realloc 제자리 확장 이야기야 [#6]"),
    ])
    res = run(s, "#6 요약해 줘")
    assert res["intent"] == "summarize" and res["intent_label"] == "요약" and res["status"] == "ok"
    assert res["tools_used"] == ["summarize_thread"]
    # 분류한 유형의 tool만 모델에게 보인다
    assert s.chat_calls[0]["tools"] == sorted(agent.INTENTS["summarize"]["tools"])
    # 첫 턴은 tool 강제(ANY), 그다음은 AUTO
    assert [c["mode"] for c in s.chat_calls] == ["ANY", "AUTO"]
    assert res["sources"] == [{"id": 6, "title": res["sources"][0]["title"]}]
    step = res["steps"][0]
    assert step["ok"] is True and step["blocked"] is False and step["args"] == {"post_id": 6}


def test_fixed_intent_skips_classification(run):
    s = ScriptedLLM(script=[("call", [("get_post", {"post_id": 9})]), ("text", "답 [#9]")])
    res = run(s, "아무거나", intent="qa")
    assert s.classify_calls == 0 and res["intent"] == "qa"


def test_tool_outside_intent_is_blocked(run):
    s = ScriptedLLM(intent="tags", script=[
        ("call", [("get_post", {"post_id": 9})]),  # tags 유형엔 get_post가 없다
        ("text", "태그를 못 정했어"),
    ])
    res = run(s)
    assert res["steps"][0]["blocked"] is True and res["steps"][0]["error_code"] == "tool_not_allowed"
    assert res["tools_used"] == []


# ---------- 반복 방지 ----------

def test_same_call_twice_is_blocked(run):
    s = ScriptedLLM(script=[
        ("call", [("get_post", {"post_id": 9})]),
        ("call", [("get_post", {"post_id": 9})]),
        ("text", "답 [#9]"),
    ])
    res = run(s)
    first, second = res["steps"]
    assert first["blocked"] is False and first["ok"] is True
    assert second["blocked"] is True and second["error_code"] == "repeated_call"
    assert res["tools_used"] == ["get_post"]
    # 막힌 이유가 모델에게 전달된다(다음 턴 history 마지막 = tool 결과 메시지)
    last = s.histories[2][-1]
    assert last.parts[0].function_response.response["error"]["code"] == "repeated_call"


def test_default_args_and_whitespace_count_as_same_call(run):
    s = ScriptedLLM(script=[
        ("call", [("search_posts", {"query": "fork printf"})]),
        ("call", [("search_posts", {"query": " fork  printf ", "k": 4})]),  # k=4는 기본값
        ("text", "답"),
    ])
    res = run(s)
    assert res["steps"][1]["error_code"] == "repeated_call"


def test_per_tool_limit(run):
    s = ScriptedLLM(script=[
        ("call", [("get_post", {"post_id": 1}), ("get_post", {"post_id": 2})]),
        ("call", [("get_post", {"post_id": 3}), ("get_post", {"post_id": 4})]),
        ("text", "답"),
    ])
    res = run(s)
    assert [st["blocked"] for st in res["steps"]] == [False, False, False, True]
    assert res["steps"][3]["error_code"] == "too_many_calls"


def test_max_steps_forces_final_answer_without_tools(run):
    script = [("call", [("search_posts", {"query": f"검색 {i}"})]) for i in range(agent.MAX_STEPS)]
    s = ScriptedLLM(script=script + [("text", "지금까지 결과로 답할게")])
    res = run(s)
    assert res["status"] == "max_steps"
    assert len(s.chat_calls) == agent.MAX_STEPS + 1
    assert s.chat_calls[-1]["mode"] == "NONE"  # 마지막은 tool을 끄고 답만
    assert res["answer"] == "지금까지 결과로 답할게"
    # MAX_CALLS_PER_TOOL을 넘은 호출은 실행되지 않았다
    executed = [st for st in res["steps"] if not st["blocked"]]
    assert len(executed) == agent.MAX_CALLS_PER_TOOL


# ---------- 실패 사유 반영 ----------

def test_tool_failure_is_passed_to_model(run):
    s = ScriptedLLM(script=[
        ("call", [("get_post", {"post_id": 9999})]),
        ("text", "9999번 글은 없어"),
    ])
    res = run(s)
    step = res["steps"][0]
    assert step["ok"] is False and step["blocked"] is False and step["error_code"] == "not_found"
    assert step["summary"] == "9999번 글이 없어."
    result_msg = s.histories[1][-1]
    assert result_msg.parts[0].function_response.response["error"]["message"] == "9999번 글이 없어."


def test_llm_error_is_logged_then_raised(run, monkeypatch):
    def boom(*a, **kw):
        raise llm.LLMError("rate_limit", "한도 초과")
    s = ScriptedLLM()
    monkeypatch.setattr(agent.llm, "generate_json", s.generate_json)
    monkeypatch.setattr(agent.llm, "chat_step", boom)
    with run.app.app_context():
        from db import get_db
        with pytest.raises(llm.LLMError):
            agent.run_agent(get_db(), "질문")
    row = runs_in(run.db_path)[-1]
    assert row["status"] == "error" and row["error"].startswith("rate_limit")


# ---------- 출처 ----------

def test_only_seen_posts_become_sources(run):
    s = ScriptedLLM(script=[
        ("call", [("get_post", {"post_id": 9})]),
        ("text", "버퍼 때문이야 [#9, #99]"),  # 99번은 tool로 본 적 없는 번호
    ])
    res = run(s)
    assert res["answer"] == "버퍼 때문이야 [#9] [#99]"  # 묶인 출처는 풀어 준다
    assert [x["id"] for x in res["sources"]] == [9]


def test_normalize_citations():
    assert agent.normalize_citations("a [#22, #3, 29] b [#5]") == "a [#22] [#3] [#29] b [#5]"


# ---------- 실행 로그 ----------

def test_run_is_logged(run):
    s = ScriptedLLM(intent="summarize", script=[
        ("call", [("summarize_thread", {"post_id": 6})]), ("text", "요약 [#6]")])
    res = run(s, "#6 요약해 줘")
    row = runs_in(run.db_path)[-1]
    assert row["id"] == res["run_id"] and row["intent"] == "summarize" and row["status"] == "ok"
    assert row["source"] == "assistant" and row["input"] == "#6 요약해 줘"
    assert '"summarize_thread"' in row["tools_used"] and row["duration_ms"] >= 0


# ---------- 점검(check) ----------

CHECK_JSON = (
    '{"verdict": "duplicate", "verdict_reason": "같은 문제야", "duplicate_of": [6, 77],'
    ' "improved_title": "malloc lab realloc util 개선 방법", "suggested_tags": ["#Malloc", "c", "malloc", "x"],'
    ' "references": [{"post_id": 24, "why": "같은 질문"}, {"post_id": 88, "why": "지어낸 글"}],'
    ' "advice": "기존 글 먼저 봐"}'
)


def test_check_flow(run):
    s = ScriptedLLM(script=[
        ("call", [("search_posts", {"query": "realloc util"})]),
        ("call", [("get_post", {"post_id": 6}), ("get_post", {"post_id": 24})]),
        ("text", CHECK_JSON),
    ])
    res = run(s, agent.check_message("realloc 점수", "realloc util이 낮아요", []), source="write", intent="check")
    assert s.classify_calls == 0
    # ANY 턴엔 스키마 없음(Gemini가 거부), 그다음 턴부터 점검 스키마
    assert [(c["mode"], c["schema"]) for c in s.chat_calls] == [("ANY", False), ("AUTO", True), ("AUTO", True)]
    r = res["result"]
    assert r["verdict"] == "duplicate" and r["verdict_label"] == "중복 의심"
    assert [p["id"] for p in r["duplicate_of"]] == [6]          # 77은 본 적 없는 번호라 빠짐
    assert [p["id"] for p in r["references"]] == [24]          # 88도 빠짐
    assert r["suggested_tags"] == ["malloc", "c", "x"]          # 소문자·# 제거·중복 제거·3개
    assert {x["id"] for x in res["sources"]} == {6, 24}
    assert res["tools_used"] == ["search_posts", "get_post"]
    assert res["steps"][1]["summary"].startswith("#006 ")  # 콘솔에 보일 한 줄 요약
    assert "판정: 중복 의심" in res["answer"]
    assert runs_in(run.db_path)[-1]["source"] == "write"


def test_duplicate_without_evidence_is_downgraded():
    raw = {"verdict": "duplicate", "duplicate_of": [99], "references": [], "suggested_tags": []}
    assert agent.clean_check_result(raw, {6: "글"})["verdict"] == "similar"


# ---------- API ----------

def test_api_agent_run(run, monkeypatch):
    s = ScriptedLLM(intent="summarize", script=[
        ("call", [("summarize_thread", {"post_id": 6})]), ("text", "요약 [#6]")])
    monkeypatch.setattr(agent.llm, "generate_json", s.generate_json)
    monkeypatch.setattr(agent.llm, "chat_step", s.chat_step)
    client = run.app.test_client()
    res = client.post("/api/agent/run", json={"message": "#6 요약해 줘"})
    assert res.status_code == 200 and res.get_json()["tools_used"] == ["summarize_thread"]

    runs = client.get("/api/agent/runs").get_json()["runs"]
    assert runs[0]["tools_used"] == ["summarize_thread"] and runs[0]["steps"][0]["tool"] == "summarize_thread"


@pytest.mark.parametrize("payload", [{}, {"message": "   "}, {"message": "x" * 501},
                                     {"mode": "check", "title": "t"}, {"mode": "check", "title": "t", "body": "b",
                                                                       "tags": "a,b,c,d"}])
def test_api_agent_run_rejects_bad_input(run, payload):
    assert run.app.test_client().post("/api/agent/run", json=payload).status_code == 400


def test_api_agent_run_rate_limit_is_429(run, monkeypatch):
    def boom(*a, **kw):
        raise llm.LLMError("rate_limit", "한도 초과")
    monkeypatch.setattr(agent.llm, "generate_json", boom)
    res = run.app.test_client().post("/api/agent/run", json={"message": "질문"})
    assert res.status_code == 429 and res.get_json()["error"] == "한도 초과"
