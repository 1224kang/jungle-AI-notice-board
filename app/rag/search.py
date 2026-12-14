# RAG 5단계: 검색 (질문과 가장 비슷한 청크 찾기)
#
# [먼저 알아 둘 것] 하는 일은 이게 전부예요.
#   1) 질문도 청크와 똑같이 임베딩한다           → 질문 벡터
#   2) 질문 벡터와 모든 청크 벡터의 유사도를 잰다  → 점수 168개
#   3) 점수가 높은 순으로 정렬해서 위에서 몇 개(TOP_K)만 고른다
#   4) 그중 점수가 너무 낮은 건 버린다 (MIN_SCORE)
#
# 1)은 embedding/embedding.py의 embed_query로 하고, 이 파일은 2)~4)만 해요.

from app.rag.chunk import RagChunk

TOP_K = 5          # 최대 몇 개의 청크를 LLM에 넘길지
MIN_SCORE = 0.55   # 이 점수보다 낮은 청크는 관련 없다고 보고 버림 (아래 힌트 5-4, [확인 방법] 참고)


# [힌트 5-1] 유사도 = 내적
#   Gemini가 돌려주는 벡터는 길이가 이미 1이에요(embedding.py에서 직접 재 봤어요).
#   길이가 1인 벡터끼리는 내적이 곧 코사인 유사도예요. 그래서 나눗셈 없이 곱해서 더하기만 하면 돼요.
#   (tfidf.py의 cosine_similarity는 벡터 길이가 제각각이라 길이로 나눠야 했던 것과 비교해 보세요)
#   값의 범위: 1에 가까울수록 비슷함, 0 근처면 관계없음
def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


# [힌트 5-2] 모든 청크에 점수를 매기고 (점수, 청크) 짝으로 만든다
# [힌트 5-3] 점수 높은 순 정렬: sorted(..., key=lambda pair: pair[0], reverse=True)
#   pair[0]이 점수예요. 청크끼리는 비교할 수 없으니 key를 꼭 줘야 해요.
#
# [힌트 5-4] 왜 MIN_SCORE가 필요한가?
#   TOP_K만 쓰면, 게시판과 전혀 관계없는 질문("오늘 점심 뭐 먹지?")에도 5개가 무조건 뽑혀요.
#   그러면 LLM이 관계없는 글을 근거로 그럴듯한 답을 지어낼 수 있어요.
#   MIN_SCORE 값은 정답이 없어요. 실제 질문 몇 개로 점수를 찍어 보고 정해야 해요.
#   (아래 [확인 방법]에서 실제로 찍어 본 점수를 적어 뒀어요)
def search(
    query_vector: list[float],
    index: list[tuple[RagChunk, list[float]]],
    top_k: int = TOP_K,
    min_score: float = MIN_SCORE,
) -> list[tuple[float, RagChunk]]:
    scored = [(dot(query_vector, vector), chunk) for chunk, vector in index]
    ranked = sorted(scored, key=lambda pair: pair[0], reverse=True)
    return [(score, chunk) for score, chunk in ranked[:top_k] if score >= min_score]


# [확인 방법] MIN_SCORE를 이렇게 정했어요
#   실제 청크 168개에 질문 11개를 넣고 1등 점수를 찍어 봤어요 (embed_query 사용).
#
#   게시판에 답이 있는 질문              | 게시판과 관계없는 질문
#   0.799  BFS 방문 표시는 언제?          | 0.507  오늘 점심 뭐 먹지?
#   0.770  RAG 검색이 이상할 때 뭘 확인해? | 0.504  축구 경기 결과
#   0.693  트랜잭션 격리 수준이 뭐야?      | 0.489  비트코인 시세 알려줘
#   0.678  주말에 뭐 만들어 볼까?          | 0.472  내일 날씨 어때?
#   0.671  파이썬 가상환경 만드는 법
#   0.603  최종 발표 어디서 해? / 최종 발표 장소
#
#   관련 질문은 0.603 이상, 관계없는 질문은 0.507 이하 → 그 사이인 0.55로 정했어요.
#   간격이 넓지 않아서 완벽하진 않아요. 글이 늘거나 CHUNK_SIZE를 바꾸면 이 표를 다시 찍어 보세요.
#   직접 찍어 보는 코드:
#       from app.db import SessionLocal
#       from app.rag.store import load_index
#       from app.rag.embedding.embedding import embed_query
#       with SessionLocal() as db:
#           index = load_index(db)
#       for score, chunk in search(embed_query("최종 발표 어디서 해?"), index, top_k=3, min_score=-1):
#           print(round(score, 3), chunk.post_id, chunk.chunk[:40])
