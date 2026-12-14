"""질문 → 검색 → LLM 답변 + 출처.   ★ 직접 구현할 파일 ★ (Day 3)

흐름:  질문 → embedder.embed(task="query") → vector_store.search → 근거 부족 판단
            → build_prompt → llm(prompt, system=SYSTEM_PROMPT) → {answer, sources}

    ★ 직접 구현할 함수: build_prompt, answer_question
                       cited_sources (개선 1: 답변에 실제로 인용된 글만 출처로)
    미리 구현한 것:     SYSTEM_PROMPT, NO_EVIDENCE_ANSWER, to_sources
                       (SYSTEM_PROMPT는 실제 답변을 보면서 자유롭게 고쳐도 된다)

embedder와 llm을 인자로 받는 이유: 테스트에서 가짜(tests/fakes.py)로 바꿔 끼우기 위해서다.
실제 서버에서는 routes/ai.py가 get_embedder()와 ask_llm을 넘긴다.

테스트:  pytest tests/test_rag.py -v
"""
import re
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
    """검색 결과를 화면에 보여 줄 출처 형식 [{"id", "title"}]으로 바꾼다.

    (개선 2) search가 max_per_post>1이면 hits에 같은 post_id가 여러 번 들어온다.
        예) [#19 chunk0, #19 chunk1, #21 chunk1] → 출처는 [#19, #21] (같은 글은 처음 나온 한 번만, 순서 유지)
        cited_sources도 마지막에 to_sources를 부르므로 여기서 한 번 고치면 둘 다 해결된다.
    """
    # TODO: 개선 2 — post_id 중복 제거 (set으로 본 번호를 기억하며 순서대로)
    seen_post_ids = set()
    result = []

    for h in hits:
        if h["post_id"] in seen_post_ids:
            continue

        seen_post_ids.add(h["post_id"])
           
        result.append({"id": h["post_id"], "title": h["title"]})

    return result


def cited_sources(answer: str, hits: list[dict]) -> list[dict]:
    """답변에서 실제로 인용한 게시글만 출처 [{"id", "title"}]로 돌려준다.

    왜 필요한가
        검색으로 찾은 글 여러 개를 근거로 넘겨도 LLM은 답에 실제로 쓴 글만 인용한다.
        예) 글 A(점수 0.78)와 글 B(0.70)가 둘 다 기준을 넘어 근거로 들어갔는데,
            답변은 A 내용만 쓰고 "(#A)"만 인용하는 경우
        → to_sources(hits)를 그대로 쓰면 답변에 쓰이지 않은 B까지 출처로 보여 준다.
          사용자는 B를 눌러 봐도 답변과 관련된 내용을 찾을 수 없다.
        LLM이 "찾지 못했습니다"라고 거절하면 인용이 없으니 출처도 비어야 한다.

    입력   answer: LLM 답변 문자열. SYSTEM_PROMPT 3번 규칙대로 "(#19)" 형식으로 인용한다.
                   LLM이 "(#19, #21)"처럼 묶어 쓰기도 하므로 괄호 모양이 아니라 "#숫자"를 찾는다.
           hits:   LLM에 근거로 넘긴 검색 결과 (score 내림차순)

    규칙 (테스트가 확인하는 것)
        - 답변에 나온 "#숫자" 중 hits에 있는 post_id만 출처로 쓴다.
          hits에 없는 번호(LLM이 지어낸 번호)는 무시한다.
        - 순서는 답변에 나온 순서가 아니라 hits 순서(점수 높은 순)를 따른다.
        - 같은 번호를 여러 번 인용해도 출처에는 한 번만 나온다.
        - 인용이 하나도 없으면 빈 리스트.

    힌트
        - re.findall(r"#(\\d+)", answer) → ["19", "21", "19"]  (문자열이니 int로 바꿔야 post_id와 비교됨)
        - 인용된 번호를 set으로 모은 뒤, hits를 순서대로 돌면서 그 set에 있는 것만 남긴다.
          (hits 순서를 따른다. 같은 글이 hits에 두 번 있어도 중복은 to_sources가 없앤다)
        - 마지막 변환은 to_sources(남은 hits)를 그대로 쓰면 된다.
    """
    # TODO: 구현
    sources = set(map(int, re.findall(r"#(\d+)", answer)))
    correct_answers = []

    for hit in hits:
        if hit["post_id"] in sources:
            correct_answers.append(hit)

    return to_sources(correct_answers)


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
    max_per_post: int = config.RAG_MAX_CHUNKS_PER_POST,
) -> dict:
    """질문에 게시판 근거로 답한다.

    출력   {"answer": str, "sources": [{"id": int, "title": str}, ...]}

    규칙
        1. 질문 임베딩은 task="query"로 만든다. (색인할 땐 "document")
        2. search(conn, 질문벡터, embedder.model, k, max_per_post)로 검색한다. (개선 2: max_per_post 넘기기)
           embedder.model을 넘겨야 색인할 때와 같은 모델의 벡터끼리만 비교된다.
        3. score가 min_score 미만인 결과는 근거로 쓰지 않는다.
        4. 남은 근거가 하나도 없으면 LLM을 부르지 않고
           {"answer": NO_EVIDENCE_ANSWER, "sources": []}를 돌려준다. (무료 한도 절약 + 환각 방지)
        5. 근거가 있으면 llm(build_prompt(...), system=SYSTEM_PROMPT)를 부르고,
           sources는 cited_sources(답변, 근거 목록)으로 만든다. (개선 1: to_sources → cited_sources로 바꿀 것)
        - LLM 호출이 실패해서 나는 LLMError는 여기서 잡지 않는다. API(routes/ai.py)에서 처리한다.

    힌트
        query_vec = embedder.embed([question], task="query")[0]   ← (1, dim) 행렬에서 첫 행
    """
    # TODO: 구현
    query_vec = embedder.embed([question], task="query")[0]
    search_results = search(conn, query_vec, embedder.model, k, max_per_post)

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
        "sources": cited_sources(answer_text, evidences),
    }
    
