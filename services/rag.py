"""질문 → 검색 → LLM 답변 + 출처.   ★ 직접 구현할 파일 ★ (Day 3)

흐름:  질문 → embedder.embed(task="query") → vector_store.search → 근거 부족 판단
            → build_prompt → llm(prompt, system=SYSTEM_PROMPT) → {answer, sources}

    ★ 직접 구현할 함수: build_prompt, answer_question
    미리 구현한 것:     SYSTEM_PROMPT, NO_EVIDENCE_ANSWER, to_sources
                       (SYSTEM_PROMPT는 실제 답변을 보면서 자유롭게 고쳐도 된다)

embedder와 llm을 인자로 받는 이유: 테스트에서 가짜(tests/fakes.py)로 바꿔 끼우기 위해서다.
실제 서버에서는 routes/ai.py가 get_embedder()와 ask_llm을 넘긴다.

테스트:  pytest tests/test_rag.py -v
"""
import sqlite3
from typing import Callable

import config
from services.embeddings import Embedder
from services.vector_store import search

SYSTEM_PROMPT = """너는 정글 학습 게시판의 질문 답변 도우미다.
규칙:
1. 아래 [게시글] 목록에 있는 내용만 근거로 답한다. 목록에 없는 내용은 지어내지 않는다.
2. 게시글만으로 답하기 어려우면 "게시판에서 관련 내용을 찾지 못했습니다"라고 답한다.
3. 답변 문장 끝에 근거가 된 게시글 번호를 (#번호) 형식으로 붙인다.
4. 한국어로 3~5문장 안에서 간결하게 답한다."""

NO_EVIDENCE_ANSWER = "게시판에서 질문과 관련된 글을 찾지 못했습니다. 질문을 바꿔 보거나 새 글로 물어보세요."


def to_sources(hits: list[dict]) -> list[dict]:
    """검색 결과를 화면에 보여 줄 출처 형식 [{"id", "title"}]으로 바꾼다. (search가 이미 post_id 중복을 없앰)"""
    return [{"id": h["post_id"], "title": h["title"]} for h in hits]


def build_prompt(question: str, hits: list[dict]) -> str:
    """LLM에 보낼 user 메시지를 만든다.

    입력   hits: search 결과 (score 내림차순)
    출력   문자열. 아래 두 가지가 반드시 들어가야 한다.
        - 게시글마다 "[#번호 제목]" 머리줄과 그 chunk의 text
        - 사용자의 질문 원문

    예시 형식 (자유롭게 바꿔도 됨)
        [게시글]
        [#24 RAG에서 chunk size는 어떻게 정하나요?]
        제목: ... 본문: ...

        [#7 ...]
        ...

        [질문]
        chunk 크기는 어떻게 정해?

    생각해 볼 것: 점수가 가장 높은 글을 앞에 둘지 뒤에 둘지 (Lost in the Middle)
    """
    # TODO: 구현
    blocks = []
    for h in hits:
        blocks.append(f"[#{h['post_id']} {h['title']}]\n{h['text']}")

    context = "\n\n".join(blocks)
    return f"[게시글]\n{context}\n\n[질문]\n{question}"




def answer_question(
    conn: sqlite3.Connection,
    question: str,
    embedder: Embedder,
    llm: Callable[..., str],
    k: int = config.RAG_TOP_K,
    min_score: float = config.RAG_MIN_SCORE,
) -> dict:
    """질문에 게시판 근거로 답한다.

    출력   {"answer": str, "sources": [{"id": int, "title": str}, ...]}

    규칙
        1. 질문 임베딩은 task="query"로 만든다. (색인할 땐 "document")
        2. search(conn, 질문벡터, embedder.model, k)로 검색한다.
           embedder.model을 넘겨야 색인할 때와 같은 모델의 벡터끼리만 비교된다.
        3. score가 min_score 미만인 결과는 근거로 쓰지 않는다.
        4. 남은 근거가 하나도 없으면 LLM을 부르지 않고
           {"answer": NO_EVIDENCE_ANSWER, "sources": []}를 돌려준다. (무료 한도 절약 + 환각 방지)
        5. 근거가 있으면 llm(build_prompt(...), system=SYSTEM_PROMPT)를 부르고,
           sources는 to_sources(근거 목록)으로 만든다.
        - LLM 호출이 실패해서 나는 LLMError는 여기서 잡지 않는다. API(routes/ai.py)에서 처리한다.

    힌트
        query_vec = embedder.embed([question], task="query")[0]   ← (1, dim) 행렬에서 첫 행
    """
    # TODO: 구현
    query_vec = embedder.embed([question], task="query")[0]
    search_results = search(conn, query_vec, embedder.model, k)

    evidences = []

    for r in search_results:
        if r["score"] < min_score:
            continue
        evidences.append(r)

    if len(evidences) == 0:
        return {"answer": NO_EVIDENCE_ANSWER, "sources": []}

    prompt = build_prompt(question, evidences)
    answer_text = llm(prompt, system=SYSTEM_PROMPT)

    return {
        "answer": answer_text,
        "sources": to_sources(evidences),
    }
    
