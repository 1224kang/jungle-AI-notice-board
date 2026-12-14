"""services/rag.py 테스트.  pytest tests/test_rag.py -v

실제 API는 부르지 않는다. StubEmbedder로 질문 벡터를 고정하고, FakeLLM으로 LLM 호출을 기록한다.
점수 설계 (질문 벡터 [1, 0]):
    post 1 [1, 0]      → 1.0
    post 2 [0.6, 0.8]  → 0.6
    post 3 [0, 1]      → 0.0
"""
import numpy as np
import pytest

from services.llm import LLMError
from services.rag import (
    NO_EVIDENCE_ANSWER,
    SYSTEM_PROMPT,
    answer_question,
    build_prompt,
    cited_sources,
    to_sources,
)
from services.vector_store import save_chunks
from tests.fakes import FakeLLM, StubEmbedder

MODEL = "fake-embedding"


@pytest.fixture
def indexed_conn(seeded_conn):
    chunks = [
        {"post_id": 1, "chunk_idx": 0, "title": "프로세스와 스레드", "text": "문맥 교환 비용 이야기"},
        {"post_id": 2, "chunk_idx": 0, "title": "malloc lab 회고", "text": "명시적 가용 리스트 구현"},
        {"post_id": 3, "chunk_idx": 0, "title": "점심 메뉴", "text": "오늘은 국밥"},
    ]
    vectors = np.array([[1, 0], [0.6, 0.8], [0, 1]], dtype=np.float32)
    save_chunks(seeded_conn, chunks, vectors, MODEL)
    seeded_conn.commit()
    return seeded_conn


def ask(conn, embedder=None, llm=None, k=3, min_score=0.5, question="스레드 문맥 교환 비용은?"):
    embedder = embedder or StubEmbedder([1, 0], model=MODEL)
    llm = llm or FakeLLM("스레드는 메모리를 공유한다 (#1). malloc 회고도 참고 (#2).")
    return answer_question(conn, question, embedder, llm, k=k, min_score=min_score), embedder, llm


# ---------- build_prompt ----------

HITS = [
    {"post_id": 24, "chunk_idx": 0, "title": "RAG chunk size", "text": "500자로 잘랐다", "score": 0.9},
    {"post_id": 7, "chunk_idx": 1, "title": "임베딩 모델 비교", "text": "차원이 768", "score": 0.7},
]


def test_build_prompt_contains_question():
    assert "chunk 크기는 어떻게 정해?" in build_prompt("chunk 크기는 어떻게 정해?", HITS)


def test_build_prompt_contains_each_post_header_and_text():
    prompt = build_prompt("질문", HITS)
    assert "[#24 RAG chunk size]" in prompt
    assert "[#7 임베딩 모델 비교]" in prompt
    assert "500자로 잘랐다" in prompt
    assert "차원이 768" in prompt


# ---------- answer_question: 근거가 있을 때 ----------

def test_answer_returns_llm_answer_and_sources(indexed_conn):
    result, _, llm = ask(indexed_conn)
    assert result["answer"] == "스레드는 메모리를 공유한다 (#1). malloc 회고도 참고 (#2)."
    assert result["sources"] == [
        {"id": 1, "title": "프로세스와 스레드"},
        {"id": 2, "title": "malloc lab 회고"},
    ]
    assert llm.calls == 1


def test_answer_embeds_question_as_query(indexed_conn):
    _, embedder, _ = ask(indexed_conn)
    assert embedder.calls == 1
    assert embedder.last_task == "query"


def test_answer_drops_hits_below_min_score(indexed_conn):
    result, _, llm = ask(indexed_conn, min_score=0.5)
    assert 3 not in [s["id"] for s in result["sources"]]  # 0.0점 글은 출처에서 빠짐
    assert "점심 메뉴" not in llm.last_prompt  # 프롬프트에도 들어가면 안 됨


def test_answer_respects_k(indexed_conn):
    result, _, _ = ask(indexed_conn, k=1)
    assert result["sources"] == [{"id": 1, "title": "프로세스와 스레드"}]


def test_answer_sends_system_prompt_and_evidence(indexed_conn):
    _, _, llm = ask(indexed_conn, question="문맥 교환이 뭐야?")
    assert llm.last_system == SYSTEM_PROMPT
    assert "문맥 교환이 뭐야?" in llm.last_prompt
    assert "문맥 교환 비용 이야기" in llm.last_prompt


# ---------- answer_question: 근거가 부족할 때 ----------

def test_no_evidence_when_all_scores_low(indexed_conn):
    result, _, llm = ask(indexed_conn, min_score=1.5)  # 어떤 점수도 1.5를 넘을 수 없음
    assert result == {"answer": NO_EVIDENCE_ANSWER, "sources": []}
    assert llm.calls == 0, "근거가 없으면 LLM을 부르지 않아야 함"


def test_no_evidence_when_index_empty(seeded_conn):
    result, _, llm = ask(seeded_conn)
    assert result == {"answer": NO_EVIDENCE_ANSWER, "sources": []}
    assert llm.calls == 0


def test_no_evidence_for_other_model_vectors(indexed_conn):
    result, _, llm = ask(indexed_conn, embedder=StubEmbedder([1, 0], model="other-model"))
    assert result["sources"] == []
    assert llm.calls == 0


# ---------- 오류 ----------

def test_llm_error_propagates(indexed_conn):
    with pytest.raises(LLMError):
        ask(indexed_conn, llm=FakeLLM(error=LLMError("한도 초과")))


# ---------- cited_sources (개선 1: 인용된 글만 출처로) ----------

CITE_HITS = [
    {"post_id": 19, "title": "malloc lab 회고", "text": "...", "score": 0.78},
    {"post_id": 21, "title": "Pintos 회고", "text": "...", "score": 0.70},
    {"post_id": 4, "title": "문맥 교환", "text": "...", "score": 0.69},
]


def test_cited_only_cited_post():
    answer = "next-fit을 적용해 올렸습니다 (#19). 단편화가 심해졌습니다 (#19)."
    assert cited_sources(answer, CITE_HITS) == [{"id": 19, "title": "malloc lab 회고"}]


def test_cited_grouped_format():
    answer = "두 회고 모두 트레이드오프를 다룹니다 (#21, #19)."
    assert [s["id"] for s in cited_sources(answer, CITE_HITS)] == [19, 21]


def test_cited_follows_hits_order_not_answer_order():
    answer = "문맥 교환 비용 (#4). malloc 회고 (#19)."
    assert [s["id"] for s in cited_sources(answer, CITE_HITS)] == [19, 4]


def test_cited_ignores_number_not_in_hits():
    answer = "관련 내용입니다 (#19). 다른 글도 있습니다 (#99)."
    assert [s["id"] for s in cited_sources(answer, CITE_HITS)] == [19]


def test_cited_none_when_llm_refuses():
    assert cited_sources("게시판에서 관련 내용을 찾지 못했습니다", CITE_HITS) == []


def test_cited_number_must_match_exactly():
    # "#1"이 "#19"의 앞부분으로 잘못 매칭되면 안 됨
    hits = [{"post_id": 1, "title": "글1", "text": "", "score": 0.9},
            {"post_id": 19, "title": "글19", "text": "", "score": 0.8}]
    assert [s["id"] for s in cited_sources("근거입니다 (#19).", hits)] == [19]


def test_answer_sources_only_cited(indexed_conn):
    result, _, _ = ask(indexed_conn, llm=FakeLLM("문맥 교환은 비쌉니다 (#1)."))
    assert result["sources"] == [{"id": 1, "title": "프로세스와 스레드"}]  # #2도 근거로 넘겼지만 인용 안 됨


def test_answer_refusal_has_no_sources(indexed_conn):
    result, _, llm = ask(indexed_conn, llm=FakeLLM("게시판에서 관련 내용을 찾지 못했습니다."))
    assert llm.calls == 1
    assert result == {"answer": "게시판에서 관련 내용을 찾지 못했습니다.", "sources": []}


# ---------- 개선 2: 같은 글의 chunk 여러 개 ----------

DUP_HITS = [
    {"post_id": 19, "chunk_idx": 0, "title": "malloc lab 회고", "text": "next-fit", "score": 0.78},
    {"post_id": 19, "chunk_idx": 1, "title": "malloc lab 회고", "text": "segregated list", "score": 0.77},
    {"post_id": 21, "chunk_idx": 1, "title": "Pintos 회고", "text": "donation", "score": 0.70},
]


def test_to_sources_dedups_same_post():
    assert to_sources(DUP_HITS) == [
        {"id": 19, "title": "malloc lab 회고"},
        {"id": 21, "title": "Pintos 회고"},
    ]


def test_to_sources_keeps_first_seen_order():
    hits = [DUP_HITS[2], DUP_HITS[0], DUP_HITS[1]]
    assert [s["id"] for s in to_sources(hits)] == [21, 19]


def test_cited_dedups_when_hits_have_same_post_twice():
    assert cited_sources("next-fit으로 올렸다 (#19). segregated list로 더 올렸다 (#19).", DUP_HITS) == [
        {"id": 19, "title": "malloc lab 회고"},
    ]


@pytest.fixture
def long_post_conn(seeded_conn):
    chunks = [
        {"post_id": 1, "chunk_idx": 0, "title": "malloc lab 회고", "text": "처음엔 next-fit"},
        {"post_id": 1, "chunk_idx": 1, "title": "malloc lab 회고", "text": "마지막엔 segregated list"},
        {"post_id": 2, "chunk_idx": 0, "title": "Pintos 회고", "text": "priority donation"},
    ]
    vectors = np.array([[1, 0], [0.9, 0.436], [0.6, 0.8]], dtype=np.float32)
    save_chunks(seeded_conn, chunks, vectors, MODEL)
    seeded_conn.commit()
    return seeded_conn


def test_answer_passes_max_per_post_to_search(long_post_conn):
    llm = FakeLLM("segregated list로 올렸다 (#1).")
    result = answer_question(long_post_conn, "질문", StubEmbedder([1, 0], model=MODEL), llm,
                             k=3, min_score=0.5, max_per_post=2)
    assert "처음엔 next-fit" in llm.last_prompt
    assert "마지막엔 segregated list" in llm.last_prompt  # 같은 글의 두 번째 chunk도 LLM에 넘어감
    assert result["sources"] == [{"id": 1, "title": "malloc lab 회고"}]  # 출처는 한 번만


def test_answer_max_per_post_one_keeps_old_behavior(long_post_conn):
    llm = FakeLLM("답 (#1).")
    answer_question(long_post_conn, "질문", StubEmbedder([1, 0], model=MODEL), llm,
                    k=3, min_score=0.5, max_per_post=1)
    assert "처음엔 next-fit" in llm.last_prompt
    assert "마지막엔 segregated list" not in llm.last_prompt
    assert "priority donation" in llm.last_prompt
