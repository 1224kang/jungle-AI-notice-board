"""게시판 MCP 서버 (Day 4).

MCP(Model Context Protocol)
  LLM 앱(Agent)이 외부 기능을 "tool"로 불러 쓰게 하는 표준 규약.
  서버는 "이런 tool이 있고, 입력은 이런 모양이야"(이름·설명·JSON 스키마)를 알려주고,
  클라이언트(Agent)는 LLM이 고른 tool을 {"name": ..., "arguments": {...}}로 호출한다.
  규약이 정해져 있으니 Claude Desktop, MCP Inspector, Day 5에 만들 Agent 어느 쪽이든 같은 서버에 붙는다.

전송: stdio
  클라이언트가 이 파일을 자식 프로세스로 띄우고, 표준입력/표준출력으로 JSON-RPC 메시지를 주고받는다.
  그래서 이 서버에서 print()로 stdout에 뭘 찍으면 메시지 줄이 깨진다. 디버그 출력은 반드시 stderr로.

tool 4개 (전부 조회용. 글을 쓰거나 지우는 tool은 없다)
  search_posts(query, k)      질문과 비슷한 글 찾기      → rag.search_posts  (generate 1 + embed 1)
  get_post(post_id)           글 본문·댓글·태그          → db.get_post       (LLM 호출 없음)
  suggest_tags(text, max_tags) 비슷한 글 태그로 kNN 추천  → rag.suggest_tags  (embed 1)
  summarize_thread(post_id)   글+댓글 요약               → summary.summarize_post (generate 1, 캐시되면 0)

detect_duplicate tool을 만들지 않은 이유
  tool은 Agent의 손발(조회·실행)이고, 판단은 Agent의 머리(LLM)가 한다.
  "비슷한 글 찾기"는 search_posts가 하고, 찾은 글이 "중복인지"는 Agent가 두 글을 읽고 판단한다.
  점수 문턱으로 중복을 단정하는 tool을 두면 "같은 주제, 다른 질문"을 가르지 못하고 판단 근거도 남지 않는다.

호출 하나의 흐름
  클라이언트 tools/call
    → (SDK) JSON 스키마로 인자 타입 검사. 실패하면 ForumMCPServer.call_tool이 공통 오류 형식으로 바꾼다
    → logged_tool 래퍼: 시간 재기 시작
        → tool 함수: check_*로 값 검증 → rag/db/summary 호출
        → 성공이면 {"ok": true, "data": ...}, 예외면 to_error_response로 {"ok": false, "error": {...}}
      → mcp_logs 테이블에 한 줄 기록
    → 결과 dict가 JSON 텍스트로 클라이언트에 간다

응답 형식 (모든 tool 공통)
  성공: {"ok": true,  "data": {...}}
  실패: {"ok": false, "error": {"code": "invalid_input", "message": "k는 1~10 사이 정수여야 해.",
                                "retryable": false}}
  code 종류: invalid_input, not_found, not_implemented, llm_rate_limit, llm_timeout,
             llm_no_key, llm_api, llm_empty, internal_error
  Day 5 Agent는 code로 분기하고(예: invalid_input이면 인자를 고쳐서 다시, retryable이면 잠시 뒤 다시),
  message는 LLM에게 그대로 보여 줘서 왜 실패했는지 알게 한다.

실행
  python mcp_server.py                     # stdio 서버로 대기(클라이언트가 띄우는 용도. 혼자 켜면 입력만 기다린다)
  npx @modelcontextprotocol/inspector python mcp_server.py   # 브라우저에서 tool을 직접 눌러 보기(Node 필요)
  python -m pytest tests/test_mcp.py tests/test_mcp_rules.py -q   # MCP 테스트

입력 검증(check_text, check_post_id, check_k)은 각 규칙의 이유를 함수 주석에 적어 뒀다.
"""
import functools
import inspect
import json
import os
import sqlite3
import sys
import time
import traceback
from contextlib import closing
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError
from mcp.types import CallToolResult, TextContent
from pydantic import ValidationError as PydanticValidationError

import db
import llm
import rag
import seed
import summary

BASE_DIR = Path(__file__).resolve().parent

# 게시판(Flask)과 같은 DB 파일을 쓴다. 테스트나 다른 DB로 띄울 땐 환경변수 FORUM_DB로 바꾼다.
DATABASE = os.getenv("FORUM_DB", str(BASE_DIR / "forum.db"))

# 입력 제한. app.py의 LIMITS와 같은 값을 쓴다(question 500, title 100 + body 5000).
QUERY_MAX_CHARS = 500
TEXT_MAX_CHARS = 5100

# llm.LLMError.kind 중 "잠시 뒤 다시 하면 될 수도 있는 것". Agent가 재시도할지 정할 때 쓴다.
RETRYABLE_LLM_KINDS = {"rate_limit", "timeout"}


# ---------- 오류 ----------

class ToolFailure(Exception):
    """tool이 "예상한" 실패. code가 응답의 error.code가 된다."""
    code = "tool_error"


class InvalidInput(ToolFailure):
    """인자 값이 규칙에 안 맞음. Agent가 인자를 고쳐서 다시 부르면 된다."""
    code = "invalid_input"


class NotFound(ToolFailure):
    """요청한 대상(글)이 없음."""
    code = "not_found"


def ok_response(data):
    return {"ok": True, "data": data}


def error_response(code, message, retryable=False):
    return {"ok": False, "error": {"code": code, "message": message, "retryable": retryable}}


def to_error_response(exc):
    """예외 → 공통 오류 응답. 예외 종류마다 code를 정한다.

    여기서 모든 예외를 응답으로 바꾸기 때문에, tool 안에서 무슨 일이 나도 서버 프로세스는 죽지 않고
    Agent는 항상 같은 모양의 답을 받는다.
    """
    if isinstance(exc, ToolFailure):
        return error_response(exc.code, str(exc))
    if isinstance(exc, NotImplementedError):
        return error_response("not_implemented", f"아직 구현 전인 부분이 있어: {exc}")
    if isinstance(exc, llm.LLMError):
        # 한도 초과·타임아웃만 재시도 가능. 키 없음·API 오류는 다시 불러도 같은 결과라 false.
        return error_response(f"llm_{exc.kind}", exc.message, retryable=exc.kind in RETRYABLE_LLM_KINDS)
    # 예상 못 한 버그. 자세한 내용(traceback)은 stderr에만 남기고 응답엔 종류만 준다.
    traceback.print_exc(file=sys.stderr)
    return error_response("internal_error", f"서버 내부 오류({type(exc).__name__})")


# ---------- 입력 검증 ----------
#
# 왜 검증하나 (목적 세 가지)
#   1) Agent(LLM)는 인자를 "그럴듯하게" 만들 뿐 규칙을 보장하지 않는다. 빈 검색어, k=100, post_id=0 같은
#      값이 실제로 온다. 그대로 실행하면 이상한 결과가 "성공"으로 돌아가서 Agent가 잘못된 걸 모른다.
#   2) 막힌 이유를 message로 돌려주면 Agent가 인자를 고쳐서 다시 부를 수 있다(자기 수정).
#      그래서 메시지에 "어느 인자가, 어떤 범위여야 하는지"를 꼭 넣는다.
#   3) 잘못된 입력으로 Gemini를 부르면 무료 티어 호출만 날린다. 검증은 LLM·DB를 부르기 전에 한다.
#
# 왜 SDK의 타입 검사만으로는 부족한가
#   tool 함수의 타입 힌트(query: str, k: int)로 SDK가 JSON 스키마를 만들고 "타입"은 검사해 준다.
#   하지만 "빈 문자열이면 안 됨", "k는 1~10", "글 번호는 1 이상" 같은 "값의 규칙"은 스키마가 모른다.
#   그건 여기서 검사하고, 걸리면 InvalidInput을 던진다. 응답 변환은 logged_tool이 한다.
#
# 타입을 여기서도 다시 보는 이유
#   SDK는 느슨하게(lax) 변환한다. MCP로 들어온 "3"은 3으로, true는 1로 바뀐 뒤 여기 도착한다.
#   그런데 Day 5 Agent가 이 tool 함수를 MCP를 거치지 않고 직접 import해서 부를 수도 있다.
#   그 경로에선 아무도 타입을 안 봐 주므로, 이 함수들이 마지막 방어선이 된다.


def _is_int(value):
    """bool을 뺀 진짜 정수인지.

    파이썬에서 bool은 int의 하위 타입이라 isinstance(True, int)가 True다(True == 1).
    그대로 두면 get_post(True)가 1번 글을 돌려주는 식으로 "말이 안 되는 입력이 조용히 성공"한다.
    9.0이나 "9"도 막는다. 정수를 기대하는 자리에 다른 타입이 왔다는 건 호출하는 쪽이 뭔가 잘못 이해했다는 신호라,
    알아서 바꿔 주기보다 알려 주는 게 낫다.
    """
    return isinstance(value, int) and not isinstance(value, bool)


def check_text(value, field, max_len):
    """문자열 인자 검사. 앞뒤 공백을 지운 값을 돌려준다.

    규칙과 이유
      - str이어야 한다: 숫자나 리스트를 문자열로 바꿔 검색하면 의도와 다른 검색이 "성공"한다.
      - 공백뿐이면 안 된다: 빈 질의를 임베딩하면 아무 의미 없는 벡터로 전체 글과 비교하게 되고,
        그 결과도 그럴듯한 점수로 나온다. 공백 제거(strip) 뒤에 비었는지 본다.
      - max_len 이하: 게시판 입력 제한(app.py LIMITS)과 맞춘다. 너무 긴 입력은 임베딩·프롬프트 비용만 키우고,
        글 하나를 통째로 붙여 넣는 식의 오용도 막는다. 길이는 공백을 지운 뒤로 잰다(앞뒤 공백은 의미가 없으니).
    예) check_text("  fork 질문 ", "query", 500) -> "fork 질문"
    """
    if not isinstance(value, str):
        raise InvalidInput(f"{field}는 문자열이어야 해.")
    value = value.strip()
    if not value:
        raise InvalidInput(f"{field}는 비어 있으면 안 돼.")
    if len(value) > max_len:
        raise InvalidInput(f"{field}는 {max_len}자 이하여야 해. (지금 {len(value)}자)")
    return value


def check_post_id(value):
    """글 번호 검사. 1 이상 정수만 통과.

    규칙과 이유
      - 정수(bool 제외): 위 _is_int 설명 참고.
      - 1 이상: SQLite AUTOINCREMENT는 1부터라 0이나 음수는 존재할 수 없는 번호다.
        DB까지 가서 "없음"을 받는 것보다 여기서 "형식이 틀림"으로 알려 주는 게 Agent에게 더 정확한 신호다.
      - 글이 실제로 있는지는 여기서 보지 않는다. 그건 DB를 조회하는 tool이 NotFound로 처리한다.
        검증 = 모양이 맞나(invalid_input), 조회 = 있나(not_found). 둘을 나눠야 Agent가 대응을 다르게 할 수 있다.
          invalid_input → 인자를 잘못 만들었으니 고쳐서 다시
          not_found     → 인자는 맞는데 그 글이 없으니 다른 글을 찾기
    """
    if not _is_int(value) or value < 1:
        raise InvalidInput(f"post_id는 1 이상 정수여야 해. (받은 값: {value!r})")
    return value


def check_k(value, field, max_value):
    """개수 인자(k, max_tags) 검사. 1 ~ max_value 사이 정수만 통과(끝값 포함).

    규칙과 이유
      - 1 이상: 0개를 달라는 호출은 의미가 없고, 음수는 슬라이싱(lst[:-1])에서 "뒤에서 하나 빼고 전부"처럼
        엉뚱하게 동작해서 오류 없이 이상한 결과를 낸다.
      - max_value 이하: 결과가 많을수록 Agent 프롬프트가 길어지고(토큰·비용), 점수 낮은 잡음이 섞인다.
        search_posts는 rag.MAX_K, suggest_tags는 게시판 태그 규칙(글당 3개)이 상한이다.
      - 메시지에 허용 범위를 넣는다: Agent가 바로 고칠 수 있게.
    """
    if not _is_int(value) or not 1 <= value <= max_value:
        raise InvalidInput(f"{field}는 1~{max_value} 사이 정수여야 해. (받은 값: {value!r})")
    return value


# ---------- DB ----------

def open_db():
    """tool 호출마다 새 연결을 연다. `with open_db() as conn:` 으로 쓰면 블록 끝에서 닫힌다.

    왜 매번 여나: SDK가 동기 tool 함수를 다른 스레드에서 돌릴 수 있는데,
    sqlite3 연결은 만든 스레드에서만 쓰는 게 기본 규칙이라 연결을 공유하지 않는다.
    연결 비용은 파일 하나 여는 정도라 작다.
    DB 파일이 없으면 게시판(app.py)과 똑같이 seed 데이터로 만든다.
    """
    if not Path(DATABASE).exists():
        seed.seed(DATABASE)
    return closing(db.connect(DATABASE))


# ---------- 호출 로그 ----------

LOG_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS mcp_logs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    tool        TEXT    NOT NULL,
    args        TEXT    NOT NULL,   -- 인자 JSON. 긴 문자열은 잘라서 저장
    ok          INTEGER NOT NULL,   -- 1 성공 / 0 실패
    error_code  TEXT,               -- 실패일 때만
    error_msg   TEXT,
    duration_ms INTEGER NOT NULL,
    created_at  TEXT    NOT NULL    -- KST
);
"""
# 왜 SQLite 테이블인가
#   파일 로그보다 "어떤 tool이 몇 번 실패했나", "평균 몇 ms 걸렸나"를 SQL 한 줄로 볼 수 있다.
#     SELECT tool, COUNT(*), AVG(duration_ms), SUM(ok = 0) FROM mcp_logs GROUP BY tool;
#   Day 5 Agent 실행 로그도 같은 DB에 두면 "Agent가 어떤 tool을 어떤 순서로 불렀나"를 이어서 볼 수 있다.

LOG_ARG_MAX_CHARS = 300  # suggest_tags의 text처럼 긴 인자를 통째로 쌓지 않으려고


def _short(value):
    if isinstance(value, str) and len(value) > LOG_ARG_MAX_CHARS:
        return value[:LOG_ARG_MAX_CHARS] + "…"
    return value


def write_log(tool, args, response, duration_ms):
    """mcp_logs에 한 줄 남긴다. 로그 실패가 tool 응답을 망치면 안 되니 예외는 삼키고 stderr에만 알린다."""
    try:
        error = response.get("error") or {}
        with open_db() as conn, conn:  # 바깥 with: 연결 닫기, 안쪽 with: commit/rollback
            conn.executescript(LOG_TABLE_SQL)
            conn.execute(
                "INSERT INTO mcp_logs (tool, args, ok, error_code, error_msg, duration_ms, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (tool,
                 json.dumps({k: _short(v) for k, v in args.items()}, ensure_ascii=False, default=str),
                 1 if response.get("ok") else 0,
                 error.get("code"), error.get("message"),
                 duration_ms, db.now_kst()),
            )
    except (sqlite3.Error, OSError, TypeError) as exc:
        print(f"[mcp_logs] 기록 실패: {exc!r}", file=sys.stderr)


def logged_tool(fn):
    """tool 함수를 감싸서 (1) 결과를 공통 형식으로 포장하고 (2) 호출 로그를 남긴다.

    tool 함수 쪽은 "성공하면 data를 return, 실패하면 raise"만 신경 쓰면 된다.
    functools.wraps가 원래 함수의 이름·docstring·시그니처(__wrapped__)를 복사해 주기 때문에
    SDK는 이 래퍼를 보고도 원래 함수의 인자(query: str, k: int = 5)로 JSON 스키마를 만든다.
    """
    sig = inspect.signature(fn)

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        bound = sig.bind_partial(*args, **kwargs)
        bound.apply_defaults()  # 기본값으로 채워진 인자(k=5)도 로그에 남게
        start = time.perf_counter()
        try:
            response = ok_response(fn(*args, **kwargs))
        except Exception as exc:  # 어떤 예외든 응답으로 바꾼다(위 to_error_response)
            response = to_error_response(exc)
        duration_ms = round((time.perf_counter() - start) * 1000)
        write_log(fn.__name__, dict(bound.arguments), response, duration_ms)
        return response

    return wrapper


# ---------- 서버 ----------

class ForumMCPServer(MCPServer):
    """SDK 단계에서 난 오류(인자 타입 불일치, 없는 tool 이름)도 공통 오류 형식으로 바꾸는 서버.

    SDK는 tool 함수를 부르기 전에 인자를 JSON 스키마로 검사한다. 예: get_post(post_id="abc")
    여기서 실패하면 우리 래퍼(logged_tool)까지 오지도 않고 SDK 기본 오류 문장이 나간다.
    그러면 Agent가 받는 실패 모양이 두 가지가 되므로, call_tool을 덮어써서 같은 형식으로 맞추고 로그도 남긴다.
    """

    async def call_tool(self, name, arguments, context=None):
        try:
            result = await super().call_tool(name, arguments, context)
        except ToolError as exc:
            if isinstance(exc, UnexpectedToolError):
                raise  # 래퍼가 모든 예외를 응답으로 바꾸므로 여기 올 일은 없다. 오면 SDK 기본 처리에 맡긴다.
            if isinstance(exc.__cause__, PydanticValidationError):
                problems = "; ".join(
                    f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in exc.__cause__.errors())
                response = error_response("invalid_input", f"인자 형식이 잘못됐어. {problems}")
            elif name not in {t.name for t in await self.list_tools()}:
                response = error_response("unknown_tool", f"{name}이라는 tool은 없어.")
            else:
                response = error_response("tool_error", str(exc))
            write_log(name, arguments or {}, response, 0)
            # is_error=True: MCP 규약상 "tool 실행 실패"라는 표시. 내용은 다른 실패와 같은 JSON.
            return CallToolResult(
                content=[TextContent(type="text", text=json.dumps(response, ensure_ascii=False))],
                is_error=True,
            )
        # 우리 래퍼가 돌려준 {"ok": false, ...}도 MCP 규약상 실패 표시(is_error)를 켠다.
        # 그래야 Claude Desktop 같은 일반 클라이언트도 실패로 알아본다. Agent는 본문의 ok만 봐도 된다.
        # content는 TextContent | ImageContent | ... 유니언이라, .text가 있는 TextContent인지 먼저 확인한다.
        # (우리 tool은 dict만 돌려서 항상 TextContent지만, 타입 검사기는 그걸 모르니 isinstance로 좁혀 준다)
        if isinstance(result, CallToolResult) and result.content and isinstance(result.content[0], TextContent):
            try:
                body = json.loads(result.content[0].text)
            except ValueError:
                body = None
            if isinstance(body, dict) and body.get("ok") is False:
                result.is_error = True
        return result


mcp = ForumMCPServer(
    "forum-qa",
    instructions=(
        "개발 스터디 게시판(C, 운영체제/PintOS, malloc, 네트워크, 알고리즘) 조회 도구. "
        "모든 응답은 {ok, data} 또는 {ok: false, error: {code, message, retryable}} 형식이다."
    ),
)

# 아래 docstring은 주석이 아니라 tool 설명(description)으로 Agent의 LLM에게 그대로 전달된다.
# 그래서 "언제 쓰는지, 무엇을 돌려주는지"를 LLM이 읽을 문장으로 쓰고, 구현 설명은 # 주석에 둔다.


@mcp.tool()
@logged_tool
def search_posts(query: str, k: int = rag.DEFAULT_K) -> dict:
    """게시판에서 질문과 의미가 비슷한 글을 찾는다(벡터 검색, 글 단위).

    비슷한 질문이 이미 있는지 확인하거나 답의 근거가 될 글을 찾을 때 쓴다.
    data.results: [{post_id, title, score(0~1, 클수록 비슷), relevant(score >= min_score), snippet}] 점수 큰 순.
    본문 전체와 댓글은 get_post로 본다.
    """
    query = check_text(query, "query", QUERY_MAX_CHARS)
    k = check_k(k, "k", rag.MAX_K)
    with open_db() as conn:
        return rag.search_posts(conn, query, k)


@mcp.tool()
@logged_tool
def get_post(post_id: int) -> dict:
    """글 하나의 제목, 본문, 작성자, 작성 시각, 태그, 댓글 전체를 가져온다.

    댓글이 없으면 아직 답변이 없는 질문이다.
    """
    post_id = check_post_id(post_id)
    with open_db() as conn:
        post = db.get_post(post_id, conn=conn)
    if post is None:
        raise NotFound(f"{post_id}번 글이 없어.")
    return post


@mcp.tool()
@logged_tool
def suggest_tags(text: str, max_tags: int = rag.MAX_SUGGESTED_TAGS) -> dict:
    """글 내용(제목+본문)에 어울리는 태그를 게시판에 이미 있는 태그 중에서 추천한다.

    비슷한 기존 글들의 태그를 유사도 점수로 가중 투표한다(새 태그를 만들지 않음).
    data.suggestions: [{tag, weight}] weight 큰 순. data.neighbors: 표를 준 비슷한 글들.
    비슷한 글이 없으면 suggestions가 빈 리스트다.
    """
    text = check_text(text, "text", TEXT_MAX_CHARS)
    max_tags = check_k(max_tags, "max_tags", rag.MAX_SUGGESTED_TAGS)
    with open_db() as conn:
        return rag.suggest_tags(conn, text, max_tags)


@mcp.tool()
@logged_tool
def summarize_thread(post_id: int) -> dict:
    """글과 댓글 토론을 '질문 / 답변 / 남은 문제' 세 줄로 요약한다.

    긴 토론의 결론만 필요할 때 쓴다. 글이 바뀌지 않았으면 저장된 요약을 돌려준다(cached: true).
    """
    post_id = check_post_id(post_id)
    with open_db() as conn:
        post = db.get_post(post_id, conn=conn)
        if post is None:
            raise NotFound(f"{post_id}번 글이 없어.")
        result = summary.summarize_post(conn, post)
    return {"post_id": post_id, "title": post["title"], "comment_count": post["comment_count"], **result}


if __name__ == "__main__":
    mcp.run()  # 기본 전송 = stdio
