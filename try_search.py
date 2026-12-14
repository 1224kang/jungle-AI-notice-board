"""실제 Gemini로 질문을 넣어 보고 검색 점수와 프롬프트, 답변을 확인하는 실험용 스크립트.

사용법
    python try_search.py "질문"              → top-k 점수만 출력 (임베딩 1회, LLM 호출 없음)
    python try_search.py "질문" --answer     → 근거 거르기 → 프롬프트 → LLM 답변까지 출력
    python try_search.py "질문" --k 10       → 더 많이 보기 (점수 분포 확인용)
    python try_search.py "질문" --per-post 1 → 게시글당 chunk 1개 (개선 2 이전과 비교)

먼저 python seed.py && python build_index.py 로 색인을 만들어 둔다.
"""
import argparse

import config
from db.database import connect
from services.embeddings import get_embedder
from services.llm import ask_llm
from services.rag import NO_EVIDENCE_ANSWER, SYSTEM_PROMPT, build_prompt, cited_sources, to_sources
from services.vector_store import search


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--k", type=int, default=config.RAG_TOP_K)
    parser.add_argument("--per-post", type=int, default=config.RAG_MAX_CHUNKS_PER_POST)
    parser.add_argument("--min-score", type=float, default=config.RAG_MIN_SCORE)
    parser.add_argument("--answer", action="store_true", help="LLM까지 호출해서 답변 보기")
    args = parser.parse_args()

    conn = connect(config.DATABASE_PATH)
    embedder = get_embedder()
    query_vec = embedder.embed([args.question], task="query")[0]
    print(f"질문 벡터: {query_vec.shape[0]}차원, 길이(norm) {float((query_vec ** 2).sum() ** 0.5):.3f}\n")

    hits = search(conn, query_vec, embedder.model, args.k, args.per_post)
    print(f"top-{args.k} chunk (게시글당 최대 {args.per_post}개, 기준 min_score={args.min_score})")
    for h in hits:
        mark = "O" if h["score"] >= args.min_score else "x"
        print(f"  {mark} {h['score']:.4f}  #{h['post_id']:<3} {h['title']}  (chunk {h['chunk_idx']})")

    if not args.answer:
        return

    evidence = [h for h in hits if h["score"] >= args.min_score]
    if not evidence:
        print(f"\n근거 없음 → LLM 호출 안 함\n{NO_EVIDENCE_ANSWER}")
        return

    prompt = build_prompt(args.question, evidence)
    print(f"\n----- system -----\n{SYSTEM_PROMPT}\n\n----- user (prompt) -----\n{prompt}\n")
    answer = ask_llm(prompt, system=SYSTEM_PROMPT)
    print(f"----- 답변 -----\n{answer}")
    print(f"\n근거로 넘긴 글: {to_sources(evidence)}")
    print(f"출처 (인용된 글만): {cited_sources(answer, evidence)}")


if __name__ == "__main__":
    main()
