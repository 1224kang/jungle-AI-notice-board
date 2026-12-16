"""services/tools.py 테스트.  pytest tests/test_tools.py -v

실제 API는 부르지 않는다. seed 게시글 35개(id 1~35)가 들어 있는 seeded_conn을 쓴다.
    #3  프로세스와 스레드의 차이 (운영체제, 2026-11-17, 댓글 2)
    #23~#28 RAG 글 (2026-12-07 ~ 12-09)
    #35 가장 최신 글 (2026-12-11 11:45)

detect_duplicate 점수 설계 (질문 벡터 [1, 0]):
    #3  [1, 0]       → 1.0
    #13 [0.8, 0.6]   → 0.8
    #24 [0.6, 0.8]   → 0.6
    #9  [0, 1]       → 0.0
"""
import json

import numpy as np
import pytest

from services.llm import LLMError
from services.tools import (
    SUGGEST_TAGS_SYSTEM,
    TOOLS,
    ToolContext,
    call_tool,
    list_tools,
    parse_tags,
    recent_tool_calls,
)
from services.vector_store import save_chunks
from tests.fakes import FakeLLM, StubEmbedder

MODEL = "fake-embedding"


def ctx_of(conn, embedder=None, llm=None):
    return ToolContext(conn=conn, embedder=embedder, llm=llm)


def logs(conn):
    return conn.execute("SELECT * FROM tool_calls ORDER BY id").fetchall()


# ---------- 등록표 ----------

def test_tools_registered():
    assert set(TOOLS) == {"get_post", "search_posts", "detect_duplicate", "suggest_tags", "create_post_draft"}


def test_list_tools_has_name_description_schema():
    specs = {t["name"]: t for t in list_tools()}
    schema = specs["get_post"]["input_schema"]
    assert schema["required"] == ["post_id"]
    assert schema["properties"]["post_id"]["type"] == "integer"
    assert specs["detect_duplicate"]["description"]


# ---------- get_post ----------

def test_get_post_returns_body_tags_comments(seeded_conn):
    res = call_tool(ctx_of(seeded_conn), "get_post", {"post_id": 3})
    assert res["ok"] is True and res["tool"] == "get_post"
    post = res["result"]
    assert post["id"] == 3
    assert "스레드" in post["title"]
    assert post["tags"] == ["운영체제", "프로세스", "스레드"]
    assert len(post["comments"]) == 2


def test_get_post_accepts_numeric_string(seeded_conn):
    res = call_tool(ctx_of(seeded_conn), "get_post", {"post_id": "3"})
    assert res["ok"] is True and res["result"]["id"] == 3


def test_get_post_not_found(seeded_conn):
    res = call_tool(ctx_of(seeded_conn), "get_post", {"post_id": 999})
    assert res == {
        "ok": False,
        "tool": "get_post",
        "error": {"code": "POST_NOT_FOUND", "message": "게시글 999를 찾을 수 없습니다."},
    }


# ---------- 입력 검증 (call_tool) ----------

@pytest.mark.parametrize(
    "args, field",
    [
        ({}, "post_id"),                      # 필수 값 없음
        ({"post_id": 0}, "post_id"),          # 1 미만
        ({"post_id": "열아홉"}, "post_id"),    # 숫자가 아님
        ({"post_id": 3, "x": 1}, "x"),        # 모르는 인자 (extra="forbid")
    ],
)
def test_invalid_arguments(seeded_conn, args, field):
    res = call_tool(ctx_of(seeded_conn), "get_post", args)
    assert res["ok"] is False
    err = res["error"]
    assert err["code"] == "INVALID_ARGUMENTS"
    assert err["message"] == "입력값이 올바르지 않습니다."
    assert field in [d["field"] for d in err["details"]]


@pytest.mark.parametrize("args", [[3], "post_id=3", 3])
def test_args_must_be_object(seeded_conn, args):
    res = call_tool(ctx_of(seeded_conn), "get_post", args)
    assert res["ok"] is False and res["error"]["code"] == "INVALID_ARGUMENTS"


def test_unknown_tool(seeded_conn):
    res = call_tool(ctx_of(seeded_conn), "delete_post", {"post_id": 3})
    assert res == {
        "ok": False,
        "tool": "delete_post",
        "error": {"code": "TOOL_NOT_FOUND", "message": "알 수 없는 tool입니다: delete_post"},
    }


def test_unexpected_exception_becomes_internal_error(seeded_conn, monkeypatch):
    def boom(ctx, args):
        raise KeyError("secret internal detail")

    monkeypatch.setattr(TOOLS["get_post"], "func", boom)
    res = call_tool(ctx_of(seeded_conn), "get_post", {"post_id": 3})
    assert res["ok"] is False
    assert res["error"] == {"code": "INTERNAL_ERROR", "message": "tool 실행 중 오류가 발생했습니다."}
    assert "secret" not in json.dumps(res, ensure_ascii=False)  # 내부 오류 내용을 밖으로 내보내지 않음


# ---------- 호출 로그 ----------

def test_log_success(seeded_conn):
    call_tool(ctx_of(seeded_conn), "get_post", {"post_id": 3})
    rows = logs(seeded_conn)
    assert len(rows) == 1
    row = rows[0]
    assert row["tool"] == "get_post"
    assert json.loads(row["args"]) == {"post_id": 3}
    assert row["ok"] == 1 and row["error_code"] is None
    assert row["duration_ms"] >= 0
    assert row["run_id"] is None
    assert row["created_at"]


def test_log_failures_too(seeded_conn):
    ctx = ctx_of(seeded_conn)
    call_tool(ctx, "get_post", {"post_id": 999})
    call_tool(ctx, "get_post", {"post_id": "열아홉"})
    call_tool(ctx, "nope", {})
    rows = logs(seeded_conn)
    assert [(r["tool"], r["ok"], r["error_code"]) for r in rows] == [
        ("get_post", 0, "POST_NOT_FOUND"),
        ("get_post", 0, "INVALID_ARGUMENTS"),
        ("nope", 0, "TOOL_NOT_FOUND"),
    ]
    assert json.loads(rows[1]["args"]) == {"post_id": "열아홉"}  # 검증 전 값 그대로, 한글 그대로


def test_log_keeps_korean_readable(seeded_conn):
    call_tool(ctx_of(seeded_conn), "search_posts", {"query": "스레드"})
    assert "스레드" in logs(seeded_conn)[0]["args"]  # 스... 로 저장되면 안 됨


def test_log_run_id(seeded_conn):
    call_tool(ctx_of(seeded_conn), "get_post", {"post_id": 3}, run_id="run-1")
    assert logs(seeded_conn)[0]["run_id"] == "run-1"


def test_log_is_committed(seeded_conn, tmp_path):
    call_tool(ctx_of(seeded_conn), "get_post", {"post_id": 3})
    assert not seeded_conn.in_transaction  # commit까지 했는지


def test_recent_tool_calls(seeded_conn):
    ctx = ctx_of(seeded_conn)
    call_tool(ctx, "get_post", {"post_id": 3})
    call_tool(ctx, "get_post", {"post_id": 999})
    recent = recent_tool_calls(seeded_conn)
    assert [r["ok"] for r in recent] == [False, True]  # 최신순
    assert recent[0]["args"] == {"post_id": 999}


# ---------- search_posts ----------

def search(conn, **args):
    res = call_tool(ctx_of(conn), "search_posts", args)
    assert res["ok"] is True, res
    return res["result"]


def test_search_no_args_returns_latest_10(seeded_conn):
    res = call_tool(ctx_of(seeded_conn), "search_posts", None)  # 인자 없이도 호출 가능
    assert res["ok"] is True
    result = res["result"]
    assert result["count"] == 10 == len(result["posts"])
    assert result["posts"][0]["id"] == 35  # 최신순


def test_search_result_fields(seeded_conn):
    post = search(seeded_conn, limit=1)["posts"][0]
    assert {"id", "title", "author", "created_at", "tags", "comment_count"} <= post.keys()


def test_search_by_tag(seeded_conn):
    ids = [p["id"] for p in search(seeded_conn, tag="운영체제", limit=20)["posts"]]
    assert ids == [35, 13, 12, 8, 6, 4, 3]


def test_search_by_query(seeded_conn):
    ids = [p["id"] for p in search(seeded_conn, query="epoll")["posts"]]
    assert ids == [16]


def test_search_by_period_inclusive(seeded_conn):
    ids = [p["id"] for p in search(seeded_conn, since="2026-12-07", until="2026-12-08", limit=20)["posts"]]
    assert ids == [26, 25, 24, 23]  # 12-08 13:30 글도 until 당일이라 포함


def test_search_conditions_are_and(seeded_conn):
    ids = [p["id"] for p in search(seeded_conn, tag="RAG", since="2026-12-09")["posts"]]
    assert ids == [34, 28, 27]


def test_search_limit(seeded_conn):
    assert search(seeded_conn, limit=3)["count"] == 3


def test_search_empty_is_not_error(seeded_conn):
    assert search(seeded_conn, query="존재하지않는키워드") == {"count": 0, "posts": []}


@pytest.mark.parametrize(
    "args",
    [
        {"limit": 0},
        {"limit": 21},
        {"since": "12월 7일"},
        {"since": "2026-12-09", "until": "2026-12-07"},  # 기간 거꾸로
    ],
)
def test_search_invalid_args(seeded_conn, args):
    res = call_tool(ctx_of(seeded_conn), "search_posts", args)
    assert res["ok"] is False and res["error"]["code"] == "INVALID_ARGUMENTS"


# ---------- detect_duplicate ----------

@pytest.fixture
def dup_conn(seeded_conn):
    chunks = [
        {"post_id": 3, "chunk_idx": 0, "title": "프로세스와 스레드의 차이", "text": "a"},
        {"post_id": 13, "chunk_idx": 0, "title": "스레드 문맥 교환이 싼 이유", "text": "b"},
        {"post_id": 13, "chunk_idx": 1, "title": "스레드 문맥 교환이 싼 이유", "text": "b2"},
        {"post_id": 24, "chunk_idx": 0, "title": "한국어 임베딩 모델", "text": "c"},
        {"post_id": 9, "chunk_idx": 0, "title": "TCP 3-way", "text": "d"},
    ]
    vectors = np.array([[1, 0], [0.8, 0.6], [0.79, 0.61], [0.6, 0.8], [0, 1]], dtype=np.float32)
    save_chunks(seeded_conn, chunks, vectors, MODEL)
    seeded_conn.commit()
    return seeded_conn


DRAFT = {"title": "프로세스랑 스레드 차이", "body": "문맥 교환 비용이 헷갈립니다"}


def detect(conn, query_vec, **kw):
    from services.tools import detect_duplicate_tool
    from schemas import DetectDuplicateArgs

    embedder = StubEmbedder(query_vec, model=MODEL)
    return detect_duplicate_tool(ctx_of(conn, embedder=embedder), DetectDuplicateArgs(**DRAFT), **kw), embedder


def test_detect_high(dup_conn):
    result, _ = detect(dup_conn, [1, 0], k=3, min_score=0.5, high_score=0.9)
    assert result["level"] == "high"
    assert result["candidates"] == [
        {"id": 3, "title": "프로세스와 스레드의 차이", "score": 1.0},
        {"id": 13, "title": "스레드 문맥 교환이 싼 이유", "score": 0.8},
        {"id": 24, "title": "한국어 임베딩 모델", "score": 0.6},
    ]  # #13은 chunk가 2개지만 한 번만


def test_detect_possible(dup_conn):
    result, _ = detect(dup_conn, [1, 0], k=3, min_score=0.5, high_score=1.01)
    assert result["level"] == "possible"


def test_detect_drops_below_min_score(dup_conn):
    result, _ = detect(dup_conn, [1, 0], k=5, min_score=0.7, high_score=0.9)
    assert [c["id"] for c in result["candidates"]] == [3, 13]


def test_detect_none(dup_conn):
    result, _ = detect(dup_conn, [-1, 0], k=3, min_score=0.5, high_score=0.9)
    assert result == {"level": "none", "candidates": []}


def test_detect_embeds_draft_as_query(dup_conn):
    _, embedder = detect(dup_conn, [1, 0])
    assert embedder.calls == 1 and embedder.last_task == "query"


def test_detect_score_is_rounded_float(dup_conn):
    result, _ = detect(dup_conn, [0.6, 0.8], k=1, min_score=0.0, high_score=0.99)
    score = result["candidates"][0]["score"]
    assert type(score) is float and score == round(score, 4)


def test_detect_via_call_tool_uses_config_defaults(dup_conn):
    res = call_tool(ctx_of(dup_conn, embedder=StubEmbedder([1, 0], model=MODEL)), "detect_duplicate", DRAFT)
    assert res["ok"] is True
    assert res["result"]["candidates"][0]["id"] == 3


def test_detect_embedding_failure_is_llm_error(dup_conn):
    class BrokenEmbedder:
        model = MODEL

        def embed(self, texts, task="document"):
            raise LLMError("quota exceeded")

    res = call_tool(ctx_of(dup_conn, embedder=BrokenEmbedder()), "detect_duplicate", DRAFT)
    assert res["ok"] is False
    assert res["error"]["code"] == "LLM_ERROR"
    assert "quota exceeded" in res["error"]["message"]


# ---------- suggest_tags ----------

@pytest.mark.parametrize(
    "text, max_tags, expected",
    [
        ("운영체제, 문맥교환, 스레드", 3, ["운영체제", "문맥교환", "스레드"]),
        ("#운영체제,#문맥교환", 3, ["운영체제", "문맥교환"]),
        ("운영체제\n문맥교환\n스레드", 3, ["운영체제", "문맥교환", "스레드"]),
        ("TCP, tcp, 네트워크", 3, ["TCP", "네트워크"]),
        ("a, b, c, d", 2, ["a", "b"]),
        (" , ,운영체제, ", 3, ["운영체제"]),
        ("가" * 31 + ", 운영체제", 3, ["운영체제"]),
        ("", 3, []),
    ],
)
def test_parse_tags(text, max_tags, expected):
    assert parse_tags(text, max_tags) == expected


def test_suggest_tags_ok(seeded_conn):
    llm = FakeLLM("운영체제, #문맥교환, 스레드, 프로세스")
    res = call_tool(ctx_of(seeded_conn, llm=llm), "suggest_tags", DRAFT | {"max_tags": 3})
    assert res == {"ok": True, "tool": "suggest_tags", "result": {"tags": ["운영체제", "문맥교환", "스레드"]}}
    assert llm.calls == 1


def test_suggest_tags_prompt(seeded_conn):
    llm = FakeLLM("운영체제")
    call_tool(ctx_of(seeded_conn, llm=llm), "suggest_tags", DRAFT)
    assert llm.last_system == SUGGEST_TAGS_SYSTEM
    p = llm.last_prompt
    assert "[기존 태그]" in p and "운영체제" in p  # 게시판에 있는 태그 목록이 들어감
    assert "프로세스랑 스레드 차이" in p and "문맥 교환 비용이 헷갈립니다" in p
    assert "최대 3개" in p  # max_tags 기본값 3
    assert p.index("[기존 태그]") < p.index("[글]")


def test_suggest_tags_empty_answer_is_no_tags(seeded_conn):
    res = call_tool(ctx_of(seeded_conn, llm=FakeLLM(" , ")), "suggest_tags", DRAFT)
    assert res["ok"] is False
    assert res["error"] == {"code": "NO_TAGS", "message": "추천할 태그를 만들지 못했습니다."}


def test_suggest_tags_llm_failure(seeded_conn):
    res = call_tool(ctx_of(seeded_conn, llm=FakeLLM(error=LLMError("timeout"))), "suggest_tags", DRAFT)
    assert res["ok"] is False and res["error"]["code"] == "LLM_ERROR"
    assert logs(seeded_conn)[0]["error_code"] == "LLM_ERROR"


@pytest.mark.parametrize("args", [{"title": "t"}, DRAFT | {"max_tags": 6}, DRAFT | {"title": "  "}])
def test_suggest_tags_invalid_args_does_not_call_llm(seeded_conn, args):
    llm = FakeLLM("운영체제")
    res = call_tool(ctx_of(seeded_conn, llm=llm), "suggest_tags", args)
    assert res["error"]["code"] == "INVALID_ARGUMENTS"
    assert llm.calls == 0  # 검증에서 막히면 LLM을 부르지 않는다


# ---------- create_post_draft (Day 5) ----------

DRAFT_JSON = json.dumps(
    {"title": "TCP 연결은 왜 3번 주고받아야 하나요?",
     "body": "## 궁금한 점\nTCP 3-way handshake가 왜 필요한지\n## 지금까지 이해한 것\n(여기에 작성)\n## 헷갈리는 부분\n(여기에 작성)",
     "tags": ["#네트워크", "TCP", "tcp", "소켓"]},
    ensure_ascii=False,
)


def test_create_post_draft_ok(seeded_conn):
    llm = FakeLLM(DRAFT_JSON)
    res = call_tool(ctx_of(seeded_conn, llm=llm), "create_post_draft", {"content": "TCP 3-way handshake가 왜 필요한지 궁금"})
    assert res["ok"] is True
    r = res["result"]
    assert r["title"] == "TCP 연결은 왜 3번 주고받아야 하나요?"
    assert "## 궁금한 점" in r["body"]
    assert r["tags"] == ["네트워크", "TCP", "소켓"]  # parse_tags로 정리 (# 제거, 대소문자 중복 제거)
    assert r["warnings"] == []
    assert "[사용자 메모]" in llm.last_prompt and "[기존 태그]" in llm.last_prompt
    assert "지어내지 않는다" in llm.last_system


def test_create_post_draft_accepts_code_block(seeded_conn):
    res = call_tool(ctx_of(seeded_conn, llm=FakeLLM(f"```json\n{DRAFT_JSON}\n```")),
                    "create_post_draft", {"content": "메모"})
    assert res["ok"] is True


def test_create_post_draft_warns_copied_title(seeded_conn):
    existing = seeded_conn.execute("SELECT id, title FROM posts ORDER BY id LIMIT 1").fetchone()
    answer = json.dumps({"title": existing["title"] + " ", "body": "본문", "tags": []}, ensure_ascii=False)
    res = call_tool(ctx_of(seeded_conn, llm=FakeLLM(answer)), "create_post_draft", {"content": "메모"})
    assert res["ok"] is True
    assert f"#{existing['id']}" in res["result"]["warnings"][0]


@pytest.mark.parametrize("answer", ["그냥 문장", '{"title": "", "body": "x"}', '{"title": "t"}'])
def test_create_post_draft_bad_answer(seeded_conn, answer):
    res = call_tool(ctx_of(seeded_conn, llm=FakeLLM(answer)), "create_post_draft", {"content": "메모"})
    assert res["error"]["code"] == "BAD_DRAFT"


def test_create_post_draft_uses_similar_post_tags(seeded_conn):
    # 모든 chunk와 질문이 같은 벡터 → 유사도 1.0 → 비슷한 글의 태그가 후보로 들어간다
    vec = np.array([1, 0, 0, 0], dtype=np.float32)
    posts = seeded_conn.execute("SELECT id, title FROM posts ORDER BY id LIMIT 2").fetchall()
    save_chunks(seeded_conn, [{"post_id": p["id"], "chunk_idx": 0, "title": p["title"], "text": "x"} for p in posts],
                np.tile(vec, (len(posts), 1)), MODEL)
    llm = FakeLLM(DRAFT_JSON)
    call_tool(ctx_of(seeded_conn, embedder=StubEmbedder(vec), llm=llm), "create_post_draft", {"content": "메모"})
    first_tag = seeded_conn.execute(
        "SELECT t.name FROM tags t JOIN post_tags pt ON pt.tag_id = t.id WHERE pt.post_id = ? LIMIT 1", (posts[0]["id"],)
    ).fetchone()["name"]
    section = llm.last_prompt.split("[기존 태그]")[0]
    assert "[비슷한 글의 태그]" in section and first_tag in section


def test_create_post_draft_invalid_args(seeded_conn):
    llm = FakeLLM(DRAFT_JSON)
    res = call_tool(ctx_of(seeded_conn, llm=llm), "create_post_draft", {"content": "  "})
    assert res["error"]["code"] == "INVALID_ARGUMENTS" and llm.calls == 0
