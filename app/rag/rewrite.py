"""검색에만 표현을 확장한다. 답변 생성에는 사용자의 원문을 전달한다."""
from fastapi import HTTPException

from app.config import settings
from app.rag.chunk import RagChunk
from app.rag.embedding.embedding import embed_query
from app.rag.search import MAX_PER_POST, MIN_SCORE, search
from app.rag.gemini_client import gemini_post
from app.rag.generate import GENERATION_MODEL


def rewrite_query(question: str) -> str | None:
    prompt = (
        "질문을 게시판 검색용 한 줄로 바꾸세요. 같은 의미의 한영 표기와 약어만 덧붙이세요. "
        "새 개념, 정답, 설명은 추가하지 마세요. 확장이 필요 없으면 원문만 반환하세요. "
        "예시: 레이지로드 → 레이지로드 lazy loading 지연 로딩"
    )
    body = {
        "systemInstruction": {"parts": [{"text": prompt}]},
        "contents": [{"role": "user", "parts": [{"text": question}]}],
        "generationConfig": {"temperature": 0},
    }
    try:
        result = gemini_post(f"{GENERATION_MODEL}:generateContent", body, timeout=8)
        parts = result["candidates"][0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
    except (HTTPException, KeyError, IndexError, TypeError, AttributeError):
        return None
    if not text or len(text) > 300 or "\n" in text or text.casefold() == question.strip().casefold():
        return None
    return text


def search_question(
    question: str,
    index: list[tuple[RagChunk, list[float]]],
    *,
    min_score: float = MIN_SCORE,
    max_per_post: int = MAX_PER_POST,
) -> list[tuple[float, RagChunk]]:
    """원문에서 근거를 하나도 찾지 못한 경우에만 한 번 더 검색한다."""
    if not index:
        return []
    hits = search(embed_query(question), index, min_score=min_score, max_per_post=max_per_post)
    if hits or not settings.rag_query_rewrite:
        return hits

    expanded = rewrite_query(question)
    if not expanded:
        return []
    # 원문 후보는 모두 문턱 미만이므로 확장문만 임베딩하고 같은 조건을 적용한다.
    return search(embed_query(expanded), index, min_score=min_score, max_per_post=max_per_post)
