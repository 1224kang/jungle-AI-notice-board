"""AI 기능 API 자리.

Day 1에서는 화면 연결만 확인할 수 있도록 501을 돌려준다.
- /api/rag/ask   → Day 3 (RAG 질의응답)
- /api/agent/run → Day 5 (Agent 실행)
"""
from flask import Blueprint

from errors import ApiError

bp = Blueprint("ai", __name__, url_prefix="/api")


@bp.post("/rag/ask")
def rag_ask():
    raise ApiError(501, "NOT_IMPLEMENTED", "RAG 질의응답은 Day 3에 구현할 예정입니다.")


@bp.post("/agent/run")
def agent_run():
    raise ApiError(501, "NOT_IMPLEMENTED", "Agent 실행은 Day 5에 구현할 예정입니다.")
