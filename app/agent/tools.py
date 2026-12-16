# Agent 3단계: function calling (4단계 루프에서 쓰는 도구 목록과 Gemini 호출)
#
# Gemini에게 도구 목록을 보여 주면, 텍스트 대신 "이 도구를 이 인자로 불러 줘"라고 답할 수 있어요.
# Gemini는 부를 도구와 인자만 정하고, 실제 실행은 우리 코드가 해요(4단계).
#
# 실제로 받은 응답의 parts:
#   [{"functionCall": {"name": "get_post_comments", "args": {"post_id": 12}, "id": "call_1077..."},
#     "thoughtSignature": "EqQBCqEBAVjVB3uz..."}]
# thoughtSignature는 4단계에서 대화를 이어 보낼 때 그 part를 그대로 돌려보내야 해요.

from fastapi import HTTPException

from app.rag.gemini_client import gemini_post
from app.rag.generate import GENERATION_MODEL
from app.tools.registry import list_tools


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
    """공통 JSON Schema에서 Gemini가 사용하는 필드만 변환한다."""
    declarations = []
    for spec in list_tools():
        if spec["name"] not in tool_names:
            continue
        schema = spec["input_schema"]
        properties = {}
        for key, field in schema["properties"].items():
            description = field["description"]
            if "default" in field:
                description += f" (기본값 {field['default']})"
            properties[key] = {
                "type": field["type"].upper(),
                "description": description,
                **{k: field[k] for k in ("minimum", "maximum") if k in field},
            }
        parameters = {"type": "OBJECT", "properties": properties}
        if "required" in schema:
            parameters["required"] = schema["required"]
        declarations.append({
            "name": spec["name"], "description": spec["description"], "parameters": parameters,
        })
    return declarations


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
