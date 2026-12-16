"""AI 기능 API.

- /api/rag/ask   → Day 3 (RAG 질의응답)   ★ rag_ask 직접 구현 ★
- /api/agent/run → Day 5 (Agent 실행, services/agent.py)
- /api/agent/runs/<run_id> → Day 5 (Agent 실행 로그 조회)

테스트:  pytest tests/test_rag_api.py -v
"""
from flask import Blueprint, current_app, jsonify, request

from db.database import get_db
from errors import ApiError
from schemas import AgentRun, RagAsk
from services.agent import get_run, run_agent
from services.embeddings import get_embedder
from services.llm import LLMError, ask_llm
from services.rag import answer_question
from services.tools import ToolContext

bp = Blueprint("ai", __name__, url_prefix="/api")


# ---------- 미리 구현한 함수 ----------

def _embedder():
    """테스트에서는 app.config["EMBEDDER"]에 가짜를 넣어 실제 API를 부르지 않는다."""
    return current_app.config.get("EMBEDDER") or get_embedder()


def _llm():
    return current_app.config.get("LLM") or ask_llm


def _json_body() -> dict:
    """요청 본문 JSON을 dict로 읽는다. 검증은 하지 않고 '읽기'만 한다.

    - JSON이 아니거나 객체({})가 아니면(예: 문자열, 배열) 400 INVALID_JSON
      silent=True: 파싱에 실패해도 예외 대신 None을 돌려줘서 위 검사로 넘어오게 한다.

    보통 pydantic 스키마와 함께 쓴다.
        req = RagAsk(**_json_body())
        1. _json_body()  → {"question": "  스레드가 뭐야? "}
        2. **           → dict를 키워드 인자로 풀기: RagAsk(question="  스레드가 뭐야? ")
        3. RagAsk(...)  → 규칙 검사 후 '검증된 객체'를 돌려줌
                          - 앞뒤 공백 제거 (str_strip_whitespace=True) → "스레드가 뭐야?"
                          - 비었거나 500자 초과면 ValidationError → errors.py가 400으로 바꿈
        4. req.question → 검증이 끝난 값 꺼내기

    _json_body()["question"]을 바로 쓰면 공백 제거와 길이 검사를 건너뛰므로,
    반드시 스키마 객체를 변수에 담아 그 값을 쓴다. (routes/posts.py의 PostCreate도 같은 방식)
    """
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise ApiError(400, "INVALID_JSON", "요청 본문은 JSON 객체여야 합니다.")
    return data


# ---------- 직접 구현할 함수 ----------

@bp.post("/rag/ask")
def rag_ask():
    """요청 {"question": "..."} → 응답 200 {"answer": "...", "sources": [{"id", "title"}]}

    규칙
        - 요청 본문 검증은 RagAsk(**_json_body())로 한다. 빈 질문이면 pydantic 오류 → 400 (errors.py가 처리)
        - answer_question(get_db(), 질문, _embedder(), _llm())을 부르고 결과를 jsonify해서 돌려준다.
        - LLMError(LLM이나 임베딩 API 실패)가 나면
          ApiError(502, "LLM_ERROR", "AI 응답을 받지 못했습니다. 잠시 후 다시 시도해 주세요.")로 바꿔서 던진다.
          (502 Bad Gateway: 우리 서버가 아니라 바깥 서비스가 실패했다는 뜻)
    """
    # TODO: 구현
    req = RagAsk(**_json_body())
    
    try:
        answer = answer_question(get_db(), req.question, _embedder(), _llm())

    except LLMError:
        raise ApiError(502, "LLM_ERROR", "AI 응답을 받지 못했습니다. 잠시 후 다시 시도해 주세요.")

    return jsonify(answer)

@bp.post("/agent/run")
def agent_run():
    """요청 {"request": "...", "title"?, "body"?, "post_id"?} → 200 Agent 결과

    tool 실패나 LLM 실패는 예외가 아니라 결과의 errors와 answer에 담겨 200으로 온다.
    (어떤 단계가 왜 실패했는지 화면에 보여 주기 위해)
    """
    req = AgentRun(**_json_body())
    ctx = ToolContext(conn=get_db(), embedder=_embedder(), llm=_llm())
    result = run_agent(ctx, req.request, title=req.title, body=req.body, post_id=req.post_id)
    return jsonify(result)


@bp.get("/agent/runs/<run_id>")
def agent_run_log(run_id: str):
    run = get_run(get_db(), run_id)
    if run is None:
        raise ApiError(404, "RUN_NOT_FOUND", f"Agent 실행 기록 {run_id}를 찾을 수 없습니다.")
    return jsonify(run)
