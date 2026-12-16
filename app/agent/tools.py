# Agent 3단계: function calling (4단계 루프에서 쓰는 도구 목록과 Gemini 호출)
#
# Gemini에게 도구 목록을 보여 주면, 텍스트 대신 "이 도구를 이 인자로 불러 줘"라고 답할 수 있어요.
# Gemini는 부를 도구와 인자만 정하고, 실제 실행은 우리 코드가 해요(4단계).
#
# 실제로 받은 응답의 parts:
#   [{"functionCall": {"name": "get_post_comments", "args": {"post_id": 12}, "id": "call_1077..."},
#     "thoughtSignature": "EqQBCqEBAVjVB3uz..."}]
# thoughtSignature는 4단계에서 대화를 이어 보낼 때 그 part를 그대로 돌려보내야 해요.

from collections.abc import Callable

from fastapi import HTTPException

from app.mcp_server import (
    detect_duplicate,
    get_active_posts,
    get_post_comments,
    search_posts,
    suggest_tags,
)
from app.rag.gemini_client import gemini_post
from app.rag.generate import GENERATION_MODEL


# 도구 설명서. Gemini는 우리 함수를 볼 수 없어서 이 설명만 보고 도구와 인자를 골라요.
#   name: app/mcp_server.py의 함수 이름과 똑같아야 해요 (4단계에서 이 이름으로 함수를 찾아요)
#   parameters: 1단계 responseSchema와 같은 문법. 이번에는 Gemini가 "도구를 부를 때" 채울 인자 모양이에요
TOOL_DECLARATIONS: list[dict] = [
    {
        "name": "search_posts",
        "description": (
            "정글 게시판에서 질문과 관련된 게시글을 의미 기반으로 검색한다. "
            "공지, 일정, 발표, 학습 질문, 프로젝트 회고처럼 게시판에 올라온 내용을 물을 때 사용한다. "
            "결과로 관련 글의 [#번호], 제목, 관련 부분, 유사도 점수를 돌려준다."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "query": {
                    "type": "STRING",
                    "description": "찾을 내용을 키워드보다 문장으로. 예: 동적 계획법(DP) 문제 푸는 방법",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "detect_duplicate",
        "description": (
            "새 게시글을 올리기 전에, 이미 비슷한 내용의 글이 게시판에 있는지 확인한다. "
            "유사도 0.8 이상인 기존 글을 중복 후보로 돌려준다."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "title": {"type": "STRING", "description": "새 글의 제목"},
                "body": {"type": "STRING", "description": "새 글의 본문"},
            },
            "required": ["title", "body"],
        },
    },
    {
        "name": "suggest_tags",
        "description": (
            "새 게시글에 붙일 태그를 게시판에 이미 있는 태그 중에서 추천한다. "
            "내용이 비슷한 기존 글들의 태그를 많이 쓰인 순서로 돌려준다."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "title": {"type": "STRING", "description": "새 글의 제목"},
                "body": {"type": "STRING", "description": "새 글의 본문"},
            },
            "required": ["title", "body"],
        },
    },
    {
        "name": "get_post_comments",
        "description": (
            "게시글 하나의 제목, 본문, 댓글 목록을 작성 시각 순서로 돌려준다. "
            "댓글 흐름을 정리하거나 댓글에서 논쟁이나 비난이 있는지 점검할 때 사용한다. "
            "글 번호를 모르면 먼저 search_posts로 찾는다."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "post_id": {"type": "INTEGER", "description": "게시글 번호. 예: [#12]이면 12"},
            },
            "required": ["post_id"],
        },
    },
    {
        "name": "get_active_posts",
        "description": (
            "최근 며칠 동안 댓글이 가장 많이 달린 게시글 몇 개를, 각 글의 댓글과 함께 한 번에 돌려준다. "
            "게시판 전체에서 논쟁이나 비난이 있는 댓글을 점검할 때, 글 번호를 모르면 먼저 호출한다. "
            "글마다 get_post_comments를 따로 부를 필요가 없다."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "days": {"type": "INTEGER", "description": "최근 며칠 (1~90). 사용자가 기간을 말하지 않으면 7"},
                "limit": {"type": "INTEGER", "description": "가져올 글 수 (1~5). 보통 3"},
            },
            # 둘 다 기본값이 있어서 required가 아니에요
        },
    },
]


# 4단계에서 이 이름으로 실제 함수를 찾아 실행해요.
#   @mcp.tool()을 붙여도 그냥 파이썬 함수로 남아 있어서 import해서 바로 부를 수 있어요.
TOOL_FUNCTIONS: dict[str, Callable[..., str]] = {
    "search_posts": search_posts,
    "detect_duplicate": detect_duplicate,
    "suggest_tags": suggest_tags,
    "get_post_comments": get_post_comments,
    "get_active_posts": get_active_posts,
}

# 요청 유형별로 Gemini에게 보여 줄 도구. 보여 주지 않은 도구는 고를 수 없어요.
#   writing_help에 detect_duplicate를 같이 주는 건 "올려도 돼? 태그도 추천해줘"처럼
#   두 가지를 묻는 요청이 writing_help로 분류돼도 중복 확인을 할 수 있게 하려고요.
#   comment_summary와 moderation에 search_posts를 주는 건 글 번호를 모를 때 찾으려고요.
#   moderation의 get_active_posts는 "게시판 전체 점검"처럼 특정 글이 없을 때 후보 글과 댓글을 한 번에 읽어요.
#   unsupported는 루프에 들어가지 않아서 없어요.
TOOLS_BY_TYPE: dict[str, list[str]] = {
    "board_qa": ["search_posts"],
    "duplicate_check": ["detect_duplicate", "search_posts"],
    "writing_help": ["suggest_tags", "detect_duplicate"],
    "comment_summary": ["get_post_comments", "search_posts"],
    "moderation": ["get_active_posts", "get_post_comments", "search_posts"],
    # 글 쓰기 화면의 "AI로 점검" 버튼 전용 (분류를 거치지 않아요). 유사 글 검색 → 상세 조회 → 태그까지 한 번에
    "post_review": ["detect_duplicate", "search_posts", "get_post_comments", "suggest_tags"],
}


def declarations_for(tool_names: list[str]) -> list[dict]:
    return [d for d in TOOL_DECLARATIONS if d["name"] in tool_names]


# contents: 지금까지의 대화 전체 (사용자 메시지, Gemini의 functionCall, 도구 결과)
#   Gemini는 이전 호출을 기억하지 못해서, 매 바퀴 처음부터 전부 보내요.
# mode
#   "ANY":  반드시 도구를 부름 → 첫 바퀴 (과제의 "도구 최소 1회 호출")
#   "AUTO": 도구를 부를지 텍스트로 답할지 Gemini가 정함 → 둘째 바퀴부터
#   "NONE": 도구를 못 부름 → 최대 횟수를 다 쓰고 답을 마무리할 때
def call_gemini(
    contents: list[dict],
    declarations: list[dict],
    mode: str,
    system_instruction: str,
    response_schema: dict | None = None,
) -> list[dict]:
    body = {
        "systemInstruction": {"parts": [{"text": system_instruction}]},
        "contents": contents,
        "tools": [{"functionDeclarations": declarations}],
        "toolConfig": {"functionCallingConfig": {"mode": mode}},
    }
    # response_schema를 주면: 도구가 필요할 땐 functionCall이 오고, 답할 땐 이 모양의 JSON 텍스트가 와요.
    #   (도구 목록과 같이 넣어도 되는 걸 실제로 보내 봐서 확인했어요)
    #   단, mode="ANY"와는 같이 못 써요. Gemini가 400을 내요:
    #   "Forced function calling (ANY mode) with a response mime type: 'application/json' is unsupported"
    #   ANY는 어차피 도구만 부르는 바퀴라 텍스트 답이 오지 않아서, 그때는 빼요.
    if response_schema is not None and mode != "ANY":
        body["generationConfig"] = {"responseMimeType": "application/json", "responseSchema": response_schema}
    result = gemini_post(f"{GENERATION_MODEL}:generateContent", body, timeout=60)
    try:
        # 파싱하지 않고 그대로 돌려줘요. {"functionCall": ...}이 올 수도, {"text": ...}가 올 수도 있어요
        return result["candidates"][0]["content"]["parts"]
    except (KeyError, IndexError, TypeError):
        raise HTTPException(status_code=502, detail="Gemini에서 에이전트 응답을 가져오지 못했어요.") from None
