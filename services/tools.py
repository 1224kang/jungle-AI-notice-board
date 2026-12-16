"""Day 4: 게시판 기능을 LLM이 부를 수 있는 tool로 노출한다.

    ★ 직접 구현할 함수 (Day 4)
        tool 4개   get_post_tool, search_posts_tool, detect_duplicate_tool, suggest_tags_tool
                   (+ suggest_tags가 쓰는 parse_tags)
        공통 처리  call_tool, log_tool_call

흐름 (러닝로그 Day 4 "데이터 흐름": tool 요청 → 입력값 검증 → 응답 JSON과 호출 로그)

    call_tool(ctx, "get_post", {"post_id": 19})
      1. 이름 확인     TOOLS에 없으면              → TOOL_NOT_FOUND
      2. 입력 검증     tool.args_model(**args)      → 실패하면 INVALID_ARGUMENTS (+ details)
      3. 실행          tool.func(ctx, 검증된 args)  → ToolError면 그 code, LLMError면 LLM_ERROR,
                                                     그 밖의 예외는 INTERNAL_ERROR
      4. 로그          성공·실패와 상관없이 tool_calls에 한 행
      → {"ok": True,  "tool": "get_post", "result": {...}}
        {"ok": False, "tool": "get_post", "error": {"code": ..., "message": ..., "details"?: [...]}}

    실패를 예외로 던지지 않고 결과로 돌려주는 이유: Day 5 Agent(LLM)가 실패 이유를 읽고
    다른 tool을 부르거나 답변에 반영할 수 있게. (러닝로그 Day 4 개념 메모 4번)

tool은 Flask에 의존하지 않는다. ctx(ToolContext)로 DB 연결·임베딩·LLM을 받아서
테스트, try_tool.py, MCP 서버, Day 5 Agent가 모두 같은 call_tool을 부른다.
"""
import json
import re
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable

from pydantic import BaseModel, ValidationError

import config
from db import posts_repo
from schemas import CreatePostDraftArgs, DetectDuplicateArgs, GetPostArgs, SearchPostsArgs, SuggestTagsArgs
from services.embeddings import Embedder
from services.llm import LLMError
from services.vector_store import search


class ToolError(Exception):
    """tool 실행 중 예상한 실패. call_tool이 잡아서 {"ok": False, "error": {...}}로 바꾼다.

    예) raise ToolError("POST_NOT_FOUND", "게시글 999를 찾을 수 없습니다.")
    """

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class ToolContext:
    """tool이 쓰는 외부 자원. LLM을 안 쓰는 tool은 embedder/llm 없이 만들어도 된다."""

    conn: sqlite3.Connection
    embedder: Embedder | None = None
    llm: Callable[..., str] | None = None


@dataclass
class Tool:
    name: str
    description: str  # LLM이 읽는 설명. 언제 쓰는지 + 언제 쓰지 말아야 하는지
    args_model: type[BaseModel]
    func: Callable[[ToolContext, Any], dict]


# ---------- tool 1: get_post ----------

def get_post_tool(ctx: ToolContext, args: GetPostArgs) -> dict:
    """게시글 하나를 본문·태그·댓글까지 돌려준다.

    출력   posts_repo.get_post 결과 그대로
           {"id", "title", "body", "author", "created_at", "tags": [...], "comments": [...]}
    규칙   없는 글이면 ToolError("POST_NOT_FOUND", "게시글 {id}를 찾을 수 없습니다.")
    힌트   posts_repo.get_post(ctx.conn, args.post_id)는 없으면 None을 돌려준다.
    """
    post = posts_repo.get_post(ctx.conn, args.post_id)
    if post is None:
        raise ToolError("POST_NOT_FOUND", f"게시글 {args.post_id}를 찾을 수 없습니다.")
    return post


# ---------- tool 2: search_posts ----------

def search_posts_tool(ctx: ToolContext, args: SearchPostsArgs) -> dict:
    """키워드·태그·기간으로 게시글 목록을 찾는다. (임베딩 아님, DB 조건 검색)

    출력   {"count": int, "posts": [{"id", "title", "author", "created_at", "tags", "comment_count"}, ...]}
           최신순, 최대 args.limit개. 결과가 없어도 실패가 아니다 → {"count": 0, "posts": []}
    힌트
        - posts_repo.list_posts(conn, tag=, q=, since=, until=, limit=)에 조건을 그대로 넘긴다.
        - since/until은 date 객체라 문자열로 바꿔서 넘긴다: args.since.isoformat() → "2026-12-07"
          (None이면 None 그대로)
    """
    posts = posts_repo.list_posts(
        ctx.conn,
        tag=args.tag,
        q=args.query,
        since=args.since.isoformat() if args.since else None,
        until=args.until.isoformat() if args.until else None,
        limit=args.limit,
    )
    return {"count": len(posts), "posts": posts}


# ---------- tool 3: detect_duplicate ----------

def detect_duplicate_tool(
    ctx: ToolContext,
    args: DetectDuplicateArgs,
    k: int = config.DUPLICATE_TOP_K,
    min_score: float = config.RAG_MIN_SCORE,
    high_score: float = config.DUPLICATE_HIGH_SCORE,
) -> dict:
    """새 글 초안과 비슷한 기존 게시글을 찾고, 중복 가능성을 판단한다. LLM은 쓰지 않는다.

    출력   {"level": "high" | "possible" | "none",
            "candidates": [{"id": int, "title": str, "score": float}, ...]}   ← score 내림차순

    규칙
        1. 초안을 "제목: {title}\\n본문: {body}" 한 덩어리로 만들어 task="query"로 임베딩한다.
           (색인 문서도 "제목: ...\\n...본문: ..." 형식이라 모양을 맞춘다. Day 2 post_to_document)
        2. Day 3 search(conn, 벡터, ctx.embedder.model, k, max_per_post=1)로 검색한다.
           중복 판단은 글 단위라 게시글당 chunk 하나면 된다.
        3. score가 min_score 미만인 결과는 후보에서 뺀다.
        4. level
           - 후보가 없으면                    "none"
           - 1등 후보 score >= high_score이면  "high"
           - 그 밖에                          "possible"
        - score는 소수 넷째 자리까지 반올림해서 넣는다. round(score, 4)

    힌트
        query_vec = ctx.embedder.embed([text], task="query")[0]
        임베딩 API가 실패하면 LLMError가 난다. 여기서 잡지 않는다. (call_tool이 LLM_ERROR로 바꾼다)
    """
    text = f"제목: {args.title}\n본문: {args.body}"
    query_vec = ctx.embedder.embed([text], task="query")[0]
    hits = search(ctx.conn, query_vec, ctx.embedder.model, k, max_per_post=1)
    candidates = [
        {"id": h["post_id"], "title": h["title"], "score": round(h["score"], 4)}
        for h in hits
        if h["score"] >= min_score
    ]
    if not candidates:
        level = "none"
    elif candidates[0]["score"] >= high_score:
        level = "high"
    else:
        level = "possible"
    return {"level": level, "candidates": candidates}


# ---------- tool 4: suggest_tags ----------

SUGGEST_TAGS_SYSTEM = """너는 정글 학습 게시판의 태그 추천 도우미다.
규칙:
1. 글의 핵심 주제를 나타내는 태그를 추천한다. 후보 목록에 있다는 이유만으로 관련 없는 태그를 고르지 않는다.
2. [비슷한 글의 태그]나 [기존 태그]에 알맞은 태그가 있으면 새로 만들지 말고 그 표기 그대로 쓴다.
3. 태그는 공백 없는 짧은 명사로 쓴다. (예: 운영체제, 문맥교환, TCP)
4. 태그만 쉼표로 구분해서 한 줄로 답한다. 설명, 번호, 따옴표는 붙이지 않는다.
"""


def popular_tags(conn: sqlite3.Connection, limit: int = 30) -> list[str]:
    """많이 쓰인 태그 순으로 이름을 돌려준다. suggest_tags 프롬프트의 [기존 태그]에 넣는다."""
    rows = conn.execute(
        """
        SELECT t.name, COUNT(*) AS n
        FROM tags t JOIN post_tags pt ON pt.tag_id = t.id
        GROUP BY t.id
        ORDER BY n DESC, t.name
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    return [r["name"] for r in rows]


def similar_post_tags(
    ctx: ToolContext,
    title: str,
    body: str,
    k: int = config.TAG_SIMILAR_POSTS,
    min_score: float = config.RAG_MIN_SCORE,
) -> list[str]:
    """초안과 비슷한 글들이 쓴 태그. 비슷한 글 순서대로, 중복 없이.

    인기 태그만 보여 주면 글 주제와 상관없는 상위 태그만 후보가 되고, 한두 번 쓰인 태그는 목록에서 빠진다.
    비슷한 글의 태그를 후보로 주면 이 글 주제에서 게시판이 이미 쓰는 표기를 LLM이 알 수 있다.

    임베딩이 없거나(ctx.embedder=None) 임베딩 호출이 실패하면 빈 목록 → 인기 태그만으로 추천한다.
    (태그 추천은 보조 기능이라 검색 실패로 tool 전체를 실패시키지 않는다)
    """
    if ctx.embedder is None:
        return []
    try:
        query_vec = ctx.embedder.embed([f"제목: {title}\n본문: {body}"], task="query")[0]
    except LLMError:
        return []
    hits = search(ctx.conn, query_vec, ctx.embedder.model, k, max_per_post=1)
    tags: list[str] = []
    seen: set[str] = set()
    for h in hits:
        if h["score"] < min_score:
            continue
        post = posts_repo.get_post(ctx.conn, h["post_id"])
        for t in (post or {}).get("tags", []):
            if t.lower() not in seen:
                seen.add(t.lower())
                tags.append(t)
    return tags


def parse_tags(text: str, max_tags: int) -> list[str]:
    """LLM 답변 문자열을 태그 리스트로 바꾼다. LLM은 규칙을 가끔 어기므로 너그럽게 읽는다.

    예) "운영체제, #문맥교환,  스레드\\n운영체제"  (max_tags=3)  → ["운영체제", "문맥교환", "스레드"]

    규칙
        - 쉼표 또는 줄바꿈으로 나눈다.
        - 앞뒤 공백을 지우고, 앞에 붙은 "#"을 지운다.
        - 빈 문자열과 30자를 넘는 것은 버린다. (PostCreate 태그 규칙과 같음)
        - 대소문자를 무시하고 중복을 없앤다. 처음 나온 것을 남기고 순서를 지킨다. ("TCP", "tcp" → "TCP")
        - 앞에서부터 max_tags개까지만.
    힌트
        re.split(r"[,\\n]", text)
        중복 확인은 이미 넣은 태그의 소문자 set을 따로 두면 쉽다.
    """
    tags: list[str] = []
    seen: set[str] = set()
    for raw in re.split(r"[,\n]", text):
        tag = raw.strip().lstrip("#").strip()
        if not tag or len(tag) > 30 or tag.lower() in seen:
            continue
        seen.add(tag.lower())
        tags.append(tag)
    return tags[:max_tags]


def suggest_tags_tool(ctx: ToolContext, args: SuggestTagsArgs) -> dict:
    """제목과 본문을 보고 태그를 추천한다. LLM을 쓴다.

    출력   {"tags": ["운영체제", "문맥교환", ...]}   (최대 args.max_tags개)

    규칙
        1. 프롬프트(user 메시지) 형식
               [비슷한 글의 태그]
               문맥교환, 스레드, ...          ← similar_post_tags(): 초안과 비슷한 글들의 태그 (Day 5)

               [기존 태그]
               운영체제, 알고리즘, ...        ← popular_tags() 상위 15개 중 위에 없는 것

               [글]
               제목: {title}
               본문: {body}

               태그를 최대 {max_tags}개 추천해줘.
        2. ctx.llm(prompt, system=SUGGEST_TAGS_SYSTEM)으로 부른다.
        3. parse_tags(답변, args.max_tags)로 정리한다.
        4. 정리한 결과가 비어 있으면 ToolError("NO_TAGS", "추천할 태그를 만들지 못했습니다.")
        - LLMError는 여기서 잡지 않는다. (call_tool이 LLM_ERROR로 바꾼다)
    """
    similar = similar_post_tags(ctx, args.title, args.body)
    seen = {t.lower() for t in similar}
    popular = [t for t in popular_tags(ctx.conn, config.TAG_POPULAR_LIMIT) if t.lower() not in seen]
    prompt = (
        f"[비슷한 글의 태그]\n{', '.join(similar) or '없음'}\n\n"
        f"[기존 태그]\n{', '.join(popular)}\n\n"
        f"[글]\n제목: {args.title}\n본문: {args.body}\n\n"
        f"태그를 최대 {args.max_tags}개 추천해줘."
    )
    answer = ctx.llm(prompt, system=SUGGEST_TAGS_SYSTEM)
    tags = parse_tags(answer, args.max_tags)
    if not tags:
        raise ToolError("NO_TAGS", "추천할 태그를 만들지 못했습니다.")
    return {"tags": tags}


# ---------- tool 5: create_post_draft (Day 5) ----------

CREATE_DRAFT_SYSTEM = """너는 정글 학습 게시판의 글쓰기 도우미다. 사용자의 메모를 게시판 질문 글 초안으로 정리한다.
규칙:
1. 반드시 JSON 객체 하나만 답한다. 코드 블록, 설명은 쓰지 않는다.
   {"title": "제목", "body": "본문", "tags": ["태그", ...]}
2. title: 질문의 핵심이 구체적으로 드러나게 40자 안팎으로 새로 짓는다.
   [기존 제목]에 있는 제목을 그대로 쓰거나 살짝만 바꿔 쓰지 않는다.
3. body: 아래 구조로 쓴다. 각 칸에는 사용자가 쓴 내용만 옮겨 담는다.
   사용자가 쓰지 않은 사실, 경험, 코드, 설명을 지어내지 않는다. 채울 내용이 없는 칸은 "(여기에 작성)"으로 남긴다.
   ## 궁금한 점
   ## 지금까지 이해한 것
   ## 헷갈리는 부분
4. tags: 글의 핵심 주제를 최대 {max_tags}개 고른다. [비슷한 글의 태그]나 [기존 태그]에 알맞은 것이 있으면 그 표기 그대로 쓰고,
   후보에 있다는 이유만으로 관련 없는 태그를 고르지 않는다.
"""


def parse_json_object(text: str) -> dict | None:
    """LLM 답에서 첫 JSON 객체를 꺼낸다. ```json 코드 블록으로 감싸 와도 읽는다. (Agent도 같이 쓴다)"""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def normalize_title(title: str) -> str:
    return re.sub(r"[\s\W_]+", "", title).lower()


def copies_existing_title(conn: sqlite3.Connection, title: str) -> int | None:
    """제목이 기존 게시글 제목과 (공백·문장부호 무시하고) 같으면 그 글 ID."""
    target = normalize_title(title)
    for row in conn.execute("SELECT id, title FROM posts"):
        if normalize_title(row["title"]) == target:
            return row["id"]
    return None


def create_post_draft_tool(ctx: ToolContext, args: CreatePostDraftArgs) -> dict:
    """메모를 게시판 글 초안(제목, 본문 구조, 태그)으로 만든다. LLM을 쓴다. 저장하지 않는다.

    출력   {"title": str, "body": str, "tags": [...], "warnings": [str, ...]}

    규칙
        - 태그 후보는 suggest_tags와 같다: 비슷한 글의 태그 + 인기 태그. LLM 호출은 한 번에 제목·본문·태그를 함께 받는다.
        - LLM 답이 JSON이 아니거나 title/body가 비면 ToolError("BAD_DRAFT")
        - 제목이 기존 글 제목과 같으면 실패시키지 않고 warnings에 남긴다. (호출한 쪽이 판단)
        - 태그는 parse_tags로 정리한다. (비어도 실패 아님)
    """
    hint_title = args.title or args.content.splitlines()[0][:100]
    similar = similar_post_tags(ctx, hint_title, args.content)
    seen = {t.lower() for t in similar}
    popular = [t for t in popular_tags(ctx.conn, config.TAG_POPULAR_LIMIT) if t.lower() not in seen]
    prompt = (
        f"[비슷한 글의 태그]\n{', '.join(similar) or '없음'}\n\n"
        f"[기존 태그]\n{', '.join(popular)}\n\n"
        + (f"[사용자가 정한 제목]\n{args.title}\n\n" if args.title else "")
        + f"[사용자 메모]\n{args.content}\n\n초안 JSON:"
    )
    answer = ctx.llm(prompt, system=CREATE_DRAFT_SYSTEM.replace("{max_tags}", str(args.max_tags)),
                     temperature=0.3, max_tokens=1500)
    data = parse_json_object(answer)
    title = data.get("title") if data else None
    body = data.get("body") if data else None
    if not isinstance(title, str) or not title.strip() or not isinstance(body, str) or not body.strip():
        raise ToolError("BAD_DRAFT", "초안을 만들지 못했습니다. (AI 응답 형식 오류)")

    raw_tags = data.get("tags")
    tags_text = ", ".join(str(t) for t in raw_tags) if isinstance(raw_tags, list) else str(raw_tags or "")
    title = title.strip()[:200]
    warnings = []
    copied = copies_existing_title(ctx.conn, title)
    if copied:
        warnings.append(f"제목이 기존 #{copied} 글 제목과 같습니다. 다른 제목을 쓰는 게 좋습니다.")
    return {
        "title": title,
        "body": body.strip()[:10_000],
        "tags": parse_tags(tags_text, args.max_tags),
        "warnings": warnings,
    }


# ---------- 등록표 ----------

TOOLS: dict[str, Tool] = {
    t.name: t
    for t in [
        Tool(
            name="get_post",
            description="게시글 ID로 제목, 본문, 태그, 댓글 전체를 조회한다. "
            "search_posts나 detect_duplicate로 찾은 글의 내용을 자세히 볼 때 쓴다.",
            args_model=GetPostArgs,
            func=get_post_tool,
        ),
        Tool(
            name="search_posts",
            description="키워드, 태그, 작성 기간으로 게시글 목록을 찾는다. 조건은 모두 선택이며 함께 쓰면 AND로 묶인다. "
            "'이번 주 글', '운영체제 태그 글'처럼 조건이 분명한 목록 요청에 쓴다. 의미가 비슷한 글 찾기에는 detect_duplicate를 쓴다.",
            args_model=SearchPostsArgs,
            func=search_posts_tool,
        ),
        Tool(
            name="detect_duplicate",
            description="새 글 초안(제목, 본문)과 의미가 비슷한 기존 게시글을 임베딩으로 찾고 중복 가능성(high/possible/none)을 판단한다. "
            "글을 올리기 전에 이미 같은 질문이 있는지 확인할 때 쓴다. 일반 질문에 답할 때는 쓰지 않는다.",
            args_model=DetectDuplicateArgs,
            func=detect_duplicate_tool,
        ),
        Tool(
            name="suggest_tags",
            description="글 제목과 본문을 보고 태그를 최대 max_tags개 추천한다. 게시판에 이미 있는 태그를 우선 쓴다. "
            "추천만 하고 저장하지 않는다.",
            args_model=SuggestTagsArgs,
            func=suggest_tags_tool,
        ),
        Tool(
            name="create_post_draft",
            description="사용자의 메모를 게시판 글 초안(새 제목, '궁금한 점/이해한 것/헷갈리는 부분' 구조의 본문, 태그)으로 만든다. "
            "글쓰기 보조나 새 글 작성을 도울 때 쓴다. 사용자가 쓰지 않은 내용은 채우지 않고 저장하지도 않는다. "
            "태그만 필요하면 suggest_tags를 쓴다.",
            args_model=CreatePostDraftArgs,
            func=create_post_draft_tool,
        ),
    ]
}


def list_tools() -> list[dict]:
    """MCP tools/list에 해당. LLM에게 보여 줄 tool 명세 목록."""
    return [
        {"name": t.name, "description": t.description, "input_schema": t.args_model.model_json_schema()}
        for t in TOOLS.values()
    ]


# ---------- 공통 처리 ----------

def validation_details(e: ValidationError) -> list[dict]:
    """pydantic 오류를 [{"field", "message"}]로 바꾼다. (errors.py의 REST 400 응답과 같은 모양)"""
    return [
        {"field": ".".join(str(p) for p in err["loc"]) or "(args)", "message": err["msg"]}
        for err in e.errors(include_url=False)
    ]


def log_tool_call(
    conn: sqlite3.Connection,
    tool: str,
    args: Any,
    ok: bool,
    error_code: str | None,
    duration_ms: int,
    run_id: str | None = None,
) -> None:
    """tool_calls 테이블에 한 행을 넣는다. commit은 call_tool이 한다.

    규칙
        - args는 json.dumps(args, ensure_ascii=False, default=str)로 저장한다.
          (한글이 \\uXXXX로 깨지지 않게, date처럼 JSON이 모르는 값은 문자열로)
        - ok는 SQLite에 0/1로 들어간다. (파이썬 bool을 그대로 넘겨도 된다)
        - created_at은 datetime.now().isoformat(timespec="seconds")
    힌트
        INSERT INTO tool_calls (run_id, tool, args, ok, error_code, duration_ms, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """
    conn.execute(
        """
        INSERT INTO tool_calls (run_id, tool, args, ok, error_code, duration_ms, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            run_id,
            tool,
            json.dumps(args, ensure_ascii=False, default=str),
            ok,
            error_code,
            duration_ms,
            datetime.now().isoformat(timespec="seconds"),
        ),
    )


def call_tool(ctx: ToolContext, name: str, args: Any = None, run_id: str | None = None) -> dict:
    """tool 하나를 검증 → 실행 → 로그까지 처리하고 결과 dict를 돌려준다. 예외를 밖으로 던지지 않는다.

    출력
        성공  {"ok": True,  "tool": name, "result": tool 반환값}
        실패  {"ok": False, "tool": name, "error": {"code": ..., "message": ...}}
              INVALID_ARGUMENTS일 때만 error에 "details": validation_details(e)를 더 넣는다.

    오류 코드
        TOOL_NOT_FOUND     TOOLS에 없는 이름          "알 수 없는 tool입니다: {name}"
        INVALID_ARGUMENTS  args가 dict가 아님, 또는 pydantic 검증 실패
                           "입력값이 올바르지 않습니다."
        (ToolError.code)   tool이 던진 ToolError      e.code, e.message 그대로
        LLM_ERROR          LLMError (임베딩·LLM 호출 실패)   "외부 AI 호출에 실패했습니다: {e}"
        INTERNAL_ERROR     그 밖의 모든 예외            "tool 실행 중 오류가 발생했습니다."
                           (내부 오류 내용은 LLM·사용자에게 그대로 보여 주지 않는다)

    규칙
        - args가 None이면 {}로 본다. (인자가 모두 선택인 search_posts를 인자 없이 부를 수 있게)
        - 검증: tool.args_model(**args)
        - 로그는 어떤 경우든(TOOL_NOT_FOUND 포함) 정확히 한 번 남기고 ctx.conn.commit()한다.
          로그의 args는 검증 전 받은 값 그대로.
        - duration_ms는 시작부터 실행 끝까지 걸린 시간(밀리초, int)

    힌트
        start = time.perf_counter()
        ...
        duration_ms = int((time.perf_counter() - start) * 1000)
        결과 dict를 만드는 부분과 로그를 남기는 부분을 나누면 깔끔하다.
        (try/except로 result 또는 error를 정한 뒤 → 마지막에 로그 한 번 → return)
    """
    start = time.perf_counter()
    raw_args = {} if args is None else args
    error: dict | None = None
    result: Any = None

    try:
        tool = TOOLS.get(name)
        if tool is None:
            raise ToolError("TOOL_NOT_FOUND", f"알 수 없는 tool입니다: {name}")
        if not isinstance(raw_args, dict):
            error = {"code": "INVALID_ARGUMENTS", "message": "입력값이 올바르지 않습니다.",
                     "details": [{"field": "(args)", "message": "args는 객체(dict)여야 합니다."}]}
        else:
            parsed = tool.args_model(**raw_args)
            result = tool.func(ctx, parsed)
    except ValidationError as e:
        error = {"code": "INVALID_ARGUMENTS", "message": "입력값이 올바르지 않습니다.",
                 "details": validation_details(e)}
    except ToolError as e:
        error = {"code": e.code, "message": e.message}
    except LLMError as e:
        error = {"code": "LLM_ERROR", "message": f"외부 AI 호출에 실패했습니다: {e}"}
    except Exception:
        error = {"code": "INTERNAL_ERROR", "message": "tool 실행 중 오류가 발생했습니다."}

    duration_ms = int((time.perf_counter() - start) * 1000)
    log_tool_call(ctx.conn, name, raw_args, error is None,
                  error["code"] if error else None, duration_ms, run_id)
    ctx.conn.commit()

    if error:
        return {"ok": False, "tool": name, "error": error}
    return {"ok": True, "tool": name, "result": result}


def recent_tool_calls(conn: sqlite3.Connection, limit: int = 20) -> list[dict]:
    """최근 tool 호출 로그. try_tool.py와 디버깅용."""
    rows = conn.execute("SELECT * FROM tool_calls ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) | {"args": json.loads(r["args"]), "ok": bool(r["ok"])} for r in rows]
