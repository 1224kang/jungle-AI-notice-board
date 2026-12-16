"""Day 5 Agent 테스트.  pytest tests/test_agent.py -v

실제 API를 부르지 않는다.
    ScriptedLLM  system 프롬프트로 어느 단계의 호출인지 알아보고 단계별로 정해 둔 답을 돌려준다.
    임베딩       StubEmbedder(질문 벡터 고정) + 게시글 벡터를 직접 저장 → 중복 후보와 점수가 항상 같다.
                 #4  = [1, 0, 0]          질문 [1,0,0]과 점수 1.0
                 #13 = [0.9, 0.436, 0]    점수 0.9
                 나머지 = [0, 0, 1]        점수 0
"""
import json

import numpy as np
import pytest

from app import create_app
from db.database import connect, init_db
from seed import insert_posts, load_seed
from services.agent import (
    CLASSIFY_SYSTEM,
    FINAL_SYSTEM,
    PLAN_SYSTEM,
    classify_by_rules,
    extract_draft_text,
    friendly_error,
    get_run,
    run_agent,
)
from services.llm import LLMError
from services.rag import SYSTEM_PROMPT as RAG_SYSTEM
from services.tools import CREATE_DRAFT_SYSTEM, SUGGEST_TAGS_SYSTEM, ToolContext
from services.vector_store import save_chunks
from tests.fakes import StubEmbedder

MODEL = "fake-embedding"
NEAR, SECOND, FAR = [1, 0, 0], [0.9, 0.436, 0], [0, 0, 1]

DRAFT_RESULT = {
    "title": "스레드 문맥 교환은 왜 프로세스보다 싼가요?",
    "body": "## 궁금한 점\n문맥 교환 비용\n## 지금까지 이해한 것\n(여기에 작성)\n## 헷갈리는 부분\n(여기에 작성)",
    "tags": ["운영체제", "문맥교환"],
}


class ScriptedLLM:
    """단계별 가짜 LLM.

    analysis  classify 답 (dict면 JSON으로, str이면 그대로, Exception이면 raise)
    plans     plan_next 답 목록. 다 쓰면 읽을 수 없는 답("모르겠음") → 기본 계획으로 진행
    final     finalize 답 (dict/str/Exception)
    """

    def __init__(self, analysis, plans=None, final=None, draft=None):
        self.analysis = analysis
        self.plans = list(plans or [])
        self.final = final if final is not None else {"answer": "최종 답변 [#4]", "suggested_title": None,
                                                      "suggestion": None}
        self.draft = draft or DRAFT_RESULT
        self.calls: list[str] = []
        self.prompts: dict[str, str] = {}

    @staticmethod
    def _out(value):
        if isinstance(value, Exception):
            raise value
        return json.dumps(value, ensure_ascii=False) if isinstance(value, dict) else value

    def __call__(self, prompt, system=None, **kwargs):
        stage = {
            CLASSIFY_SYSTEM: "classify",
            PLAN_SYSTEM: "plan",
            FINAL_SYSTEM: "final",
            RAG_SYSTEM: "rag",
            SUGGEST_TAGS_SYSTEM: "suggest_tags",
        }.get(system)
        if stage is None and system and system.startswith(CREATE_DRAFT_SYSTEM[:30]):
            stage = "create_post_draft"
        self.calls.append(stage)
        self.prompts[stage] = prompt
        if stage == "classify":
            return self._out(self.analysis)
        if stage == "plan":
            return self._out(self.plans.pop(0)) if self.plans else "모르겠음"
        if stage == "final":
            return self._out(self.final)
        if stage == "rag":
            return "스레드는 메모리를 공유해서 문맥 교환이 싸다 [#4]"
        if stage == "suggest_tags":
            return "운영체제, 문맥교환"
        if stage == "create_post_draft":
            return self._out(self.draft)
        raise AssertionError(f"알 수 없는 LLM 호출: {system!r}")


def analysis(rtype, draft=None):
    return {"type": rtype, "draft": draft}


def tool_plan(tool, args):
    return {"thought": "테스트", "action": "tool", "tool": tool, "args": args}


@pytest.fixture
def conn(tmp_path):
    c = connect(tmp_path / "agent.db")
    init_db(c)
    insert_posts(c, load_seed())
    rows = c.execute("SELECT id, title FROM posts ORDER BY id").fetchall()
    vectors = {4: NEAR, 13: SECOND}
    save_chunks(
        c,
        [{"post_id": r["id"], "chunk_idx": 0, "title": r["title"], "text": r["title"]} for r in rows],
        np.array([vectors.get(r["id"], FAR) for r in rows], dtype=np.float32),
        MODEL,
    )
    c.commit()
    yield c
    c.close()


def run(conn, llm, request="요청", query_vec=NEAR, **kwargs):
    ctx = ToolContext(conn=conn, embedder=StubEmbedder(query_vec, model=MODEL), llm=llm)
    return run_agent(ctx, request, **kwargs)


def tool_steps(result):
    return [s for s in result["steps"] if s.get("tool")]


# ---------- 요청 분석 ----------

def test_analysis_llm_json_gives_type_and_draft(conn):
    llm = ScriptedLLM(analysis("writing", "TCP 3-way handshake가 왜 필요한지 궁금하다"))
    r = run(conn, llm, "TCP 관련해서 하나 올리고 싶은데 뭐라고 쓰면 좋을까")
    assert (r["type"], r["classified_by"], r["draft_by"]) == ("writing", "llm", "llm")
    assert r["draft"]["body"] == "TCP 3-way handshake가 왜 필요한지 궁금하다"
    assert r["steps"][0]["summary"].startswith("요청 분석: writing (분류 llm), 초안 출처 llm")


def test_analysis_reads_json_in_code_block(conn):
    llm = ScriptedLLM('```json\n{"type": "qa", "draft": null}\n```')
    assert run(conn, llm)["type"] == "qa"


def test_analysis_type_only_answer_uses_regex_draft(conn):
    llm = ScriptedLLM("writing")
    r = run(conn, llm, "TCP가 왜 필요한지 궁금하다는 글을 쓰려는데 제목과 태그를 추천해줘")
    assert (r["type"], r["classified_by"], r["draft_by"]) == ("writing", "llm", "rules")
    assert r["draft"]["body"] == "TCP가 왜 필요한지 궁금하다"


def test_analysis_llm_failure_falls_back_to_rules(conn):
    llm = ScriptedLLM(LLMError("503 UNAVAILABLE"))
    r = run(conn, llm, "이 질문 게시판에 올려도 될까요?")
    assert (r["type"], r["classified_by"]) == ("duplicate_check", "rules")


def test_form_draft_wins_over_llm_draft(conn):
    llm = ScriptedLLM(analysis("duplicate_check", "무시될 내용"))
    r = run(conn, llm, "올려도 될까?", title="폼 제목", body="폼 본문")
    assert r["draft_by"] == "form"
    assert r["draft"] == {"title": "폼 제목", "body": "폼 본문", "user_title": "폼 제목"}
    draft_call = next(s for s in tool_steps(r) if s["tool"] == "create_post_draft")
    assert draft_call["args"] == {"content": "폼 본문", "title": "폼 제목"}


@pytest.mark.parametrize("request_text, has_draft, post_id, expected", [
    ("이 질문 올려도 될까요?", False, None, "duplicate_check"),
    ("중복 글인지 봐줘", False, None, "duplicate_check"),
    ("18번 글 댓글 요약해줘", False, None, "summary"),
    ("댓글 흐름 정리해줘", False, 3, "summary"),
    ("이번 주 많이 나온 주제 알려줘", False, None, "weekly_report"),
    ("제목 추천해줘", False, None, "writing"),
    ("프로세스와 스레드 차이 알려줘", False, None, "qa"),
])
def test_classify_by_rules(request_text, has_draft, post_id, expected):
    assert classify_by_rules(request_text, has_draft, post_id) == expected


@pytest.mark.parametrize("text, expected", [
    ("TCP 3-way handshake가 왜 필요한지 궁금하다는 글을 쓰려는데 제목과 태그를 추천해줘",
     "TCP 3-way handshake가 왜 필요한지 궁금하다"),
    ("프로세스와 스레드 차이를 공부했는데 문맥 교환 비용이 헷갈립니다. 이 질문을 게시판에 올려도 될까요?",
     "프로세스와 스레드 차이를 공부했는데 문맥 교환 비용이 헷갈립니다."),
    ("LRU 캐시 구현이 어려워요, 태그 좀 추천해줘", "LRU 캐시 구현이 어려워요"),
    ("제목과 태그를 추천해줘", "제목과 태그를 추천해줘"),  # 다 지워지면 원문 유지
])
def test_extract_draft_text(text, expected):
    assert extract_draft_text(text) == expected


# ---------- 유형별 흐름 ----------

def test_duplicate_check_full_flow(conn):
    llm = ScriptedLLM(analysis("duplicate_check"),
                      final={"answer": "#4와 거의 같아요", "suggested_title": "무시됨", "suggestion": "comment"})
    r = run(conn, llm, "올려도 될까?", body="문맥 교환 비용이 헷갈립니다")

    assert r["tools_used"] == ["detect_duplicate", "get_post", "create_post_draft"]
    assert r["duplicate"] == {"level": "high"}
    assert r["suggestion"] == "comment"
    assert [p["id"] for p in r["related_posts"]] == [4, 13]
    # 제목·본문·태그는 최종 LLM이 아니라 create_post_draft tool 결과
    assert r["suggested_title"] == DRAFT_RESULT["title"]
    assert r["suggested_body"] == DRAFT_RESULT["body"]
    assert r["suggested_tags"] == DRAFT_RESULT["tags"]
    assert r["status"] == "completed" and r["errors"] == []
    # 1등 후보를 get_post로 확인
    assert tool_steps(r)[1]["args"] == {"post_id": 4}


def test_duplicate_none_suggests_new_post(conn):
    llm = ScriptedLLM(analysis("duplicate_check"), final="JSON 아님")  # suggestion 없음 → 중복 수준으로 결정
    r = run(conn, llm, "올려도 될까?", body="완전히 새로운 주제", query_vec=[0, 1, 0])
    assert r["duplicate"] == {"level": "none"}
    assert r["suggestion"] == "new_post"
    assert "get_post" not in r["tools_used"]  # 후보가 없으면 상세 조회를 건너뛴다
    assert r["answer"] == "JSON 아님"  # JSON이 아니면 원문을 답변으로


def test_qa_uses_rag_answer_without_final_llm(conn):
    llm = ScriptedLLM(analysis("qa"))
    r = run(conn, llm, "스레드 문맥 교환 비용 설명한 글 찾아줘")
    assert r["tools_used"] == ["rag_answer"]
    assert r["answer"] == "스레드는 메모리를 공유해서 문맥 교환이 싸다 [#4]"
    assert r["related_posts"][0]["id"] == 4
    assert "final" not in llm.calls


def test_writing_uses_create_post_draft(conn):
    llm = ScriptedLLM(analysis("writing", "TCP 질문"))
    r = run(conn, llm, "TCP 질문 글 제목 추천해줘")
    assert r["tools_used"] == ["create_post_draft"]
    assert r["suggested_title"] == DRAFT_RESULT["title"]
    assert r["suggestion"] is None


def test_summary_reads_post_and_finds_id_in_text(conn):
    llm = ScriptedLLM(analysis("summary"), final={"answer": "요약", "suggested_title": "버려야 함"})
    r = run(conn, llm, "18번 게시글 댓글 흐름을 정리해줘")
    assert tool_steps(r)[0]["args"] == {"post_id": 18}
    assert r["answer"] == "요약"
    assert r["suggested_title"] is None  # summary에서는 제목을 받지 않는다
    assert "[도구 결과]" in llm.prompts["final"] and "get_post" in llm.prompts["final"]


def test_weekly_report_counts_tags(conn):
    llm = ScriptedLLM(analysis("weekly_report"))
    r = run(conn, llm, "이번 주 많이 나온 주제")
    args = tool_steps(r)[0]["args"]
    assert tool_steps(r)[0]["tool"] == "search_posts" and args["limit"] == 20 and "since" in args
    assert "top_tags" in r


# ---------- 안전장치 ----------

def test_tool_failure_is_reported_in_answer(conn):
    llm = ScriptedLLM(analysis("summary"))
    r = run(conn, llm, "댓글 흐름 정리해줘")  # post_id 없음 → get_post 검증 실패
    assert r["status"] == "completed_with_errors"
    assert r["errors"] == [{"tool": "get_post", "code": "INVALID_ARGUMENTS",
                            "message": "입력값이 올바르지 않습니다. (post_id: Field required)"}]
    assert "[처리하지 못한 단계]" in r["answer"] and "post_id: Field required" in r["answer"]
    assert "final" not in llm.calls  # 성공한 tool이 없으면 최종 LLM을 부르지 않는다


def test_same_call_is_not_repeated(conn):
    same = tool_plan("get_post", {"post_id": 4})
    llm = ScriptedLLM(analysis("summary"), plans=[same, same, same])
    r = run(conn, llm, "4번 글 요약", post_id=4)
    assert r["status"] == "repeat_stopped"
    assert [s["tool"] for s in tool_steps(r)] == ["get_post"]


def test_same_tool_at_most_twice(conn):
    plans = [tool_plan("get_post", {"post_id": i}) for i in (1, 2, 3)]
    r = run(conn, ScriptedLLM(analysis("summary"), plans=plans), "글 비교", post_id=1)
    assert r["status"] == "repeat_stopped"
    assert len(tool_steps(r)) == 2


def test_max_steps(conn):
    plans = [tool_plan("get_post", {"post_id": 1}), tool_plan("search_posts", {"query": "스레드"})]
    r = run(conn, ScriptedLLM(analysis("summary"), plans=plans), "요약", post_id=1, max_steps=1)
    assert r["status"] == "max_steps"
    assert len(tool_steps(r)) == 1


def test_unreadable_plan_uses_default_step(conn):
    r = run(conn, ScriptedLLM(analysis("summary"), plans=["이건 JSON이 아님"]), "요약", post_id=1)
    assert tool_steps(r)[0]["planner"] == "default"


def test_unknown_tool_in_plan_uses_default_step(conn):
    r = run(conn, ScriptedLLM(analysis("summary"), plans=[tool_plan("delete_post", {})]), "요약", post_id=1)
    first = tool_steps(r)[0]
    assert (first["tool"], first["planner"]) == ("get_post", "default")


def test_final_llm_failure_keeps_tool_results(conn):
    llm = ScriptedLLM(analysis("duplicate_check"), final=LLMError("LLM 호출 실패: 503 UNAVAILABLE. {...}"))
    r = run(conn, llm, "올려도 될까?", body="문맥 교환 비용")
    assert r["suggested_title"] == DRAFT_RESULT["title"]  # tool 결과라 남는다
    assert "중복 점검: 거의 같은 글이 이미 있습니다." in r["answer"]
    assert "[#4 " in r["answer"]
    assert r["errors"][-1]["tool"] == "final_answer"
    assert "503" in r["errors"][-1]["message"] and "{" not in r["errors"][-1]["message"]


@pytest.mark.parametrize("raw, expected_part", [
    ("503 UNAVAILABLE {'error': ...}", "혼잡"),
    ("429 RESOURCE_EXHAUSTED", "한도"),
    ("GEMINI_API_KEY가 설정되지 않았습니다", "키"),
    ("짧은 오류", "짧은 오류"),
])
def test_friendly_error(raw, expected_part):
    assert expected_part in friendly_error(raw)


# ---------- 로그 ----------

def test_run_is_logged_and_tool_calls_share_run_id(conn):
    r = run(conn, ScriptedLLM(analysis("duplicate_check")), "올려도 될까?", body="문맥 교환")
    saved = get_run(conn, r["run_id"])
    assert saved["type"] == "duplicate_check" and saved["status"] == "completed"
    assert saved["tools_used"] == r["tools_used"]
    assert saved["steps"] == json.loads(json.dumps(r["steps"], default=str))
    calls = conn.execute("SELECT tool FROM tool_calls WHERE run_id = ? ORDER BY id", (r["run_id"],)).fetchall()
    assert [c["tool"] for c in calls] == r["tools_used"]


def test_rag_answer_is_logged_like_a_tool(conn):
    r = run(conn, ScriptedLLM(analysis("qa")), "스레드 글 찾아줘")
    row = conn.execute("SELECT tool, ok FROM tool_calls WHERE run_id = ?", (r["run_id"],)).fetchone()
    assert (row["tool"], row["ok"]) == ("rag_answer", 1)


# ---------- API ----------

@pytest.fixture
def client(conn, tmp_path):
    db_path = conn.execute("PRAGMA database_list").fetchone()["file"]
    app = create_app({
        "DATABASE": db_path,
        "TESTING": True,
        "EMBEDDER": StubEmbedder(NEAR, model=MODEL),
        "LLM": ScriptedLLM(analysis("duplicate_check")),
    })
    return app.test_client()


def test_api_agent_run_and_log(client):
    res = client.post("/api/agent/run", json={"request": "올려도 될까?", "body": "문맥 교환 비용"})
    assert res.status_code == 200
    body = res.get_json()
    assert body["type"] == "duplicate_check" and body["tools_used"]
    log = client.get(f"/api/agent/runs/{body['run_id']}")
    assert log.status_code == 200 and log.get_json()["id"] == body["run_id"]


def test_api_unknown_run_is_404(client):
    res = client.get("/api/agent/runs/nope")
    assert res.status_code == 404 and res.get_json()["error"]["code"] == "RUN_NOT_FOUND"


@pytest.mark.parametrize("payload", [{}, {"request": " "}, {"request": "a" * 2001}, {"request": "x", "post_id": 0}])
def test_api_validates_input(client, payload):
    assert client.post("/api/agent/run", json=payload).status_code == 400
