"""chunk와 임베딩 벡터를 SQLite의 chunks 테이블에 저장하고, 벡터 사이 유사도를 계산하는 모듈.

    ★ 직접 구현할 함수: cosine_similarity, save_chunks, index_posts (Day 2)
                       search (Day 3)
    미리 구현한 함수:   to_blob, from_blob, load_chunks (단순 변환과 조회라서 먼저 만들어 둠)

테스트:  pytest tests/test_vector_store.py -v
"""
import sqlite3

import numpy as np

from services.embeddings import Embedder
from services.rag_docs import build_chunks


# ---------- 미리 구현한 함수 ----------

def to_blob(vec: np.ndarray) -> bytes:
    """float32 벡터를 SQLite BLOB 컬럼에 넣을 수 있는 bytes로 바꾼다."""
    return np.asarray(vec, dtype=np.float32).tobytes()


def from_blob(blob: bytes) -> np.ndarray:
    """BLOB에서 꺼낸 bytes를 float32 벡터로 되돌린다. 차원 수는 bytes 길이를 4로 나눈 값이 된다."""
    return np.frombuffer(blob, dtype=np.float32)


def load_chunks(conn: sqlite3.Connection, model: str) -> tuple[list[dict], np.ndarray]:
    """지정한 model로 만든 chunk 전체와, 그 벡터들을 쌓은 (n, dim) 행렬을 돌려준다.

    다른 모델로 만든 벡터는 질문 벡터와 비교할 수 없으므로 model 컬럼으로 거른다.
    """
    rows = conn.execute(
        "SELECT post_id, chunk_idx, title, text, embedding FROM chunks"
        " WHERE model = ? ORDER BY post_id, chunk_idx",
        (model,),
    ).fetchall()
    chunks = [
        {
            "chunk_id": f"{r['post_id']}-{r['chunk_idx']}",
            "post_id": r["post_id"],
            "chunk_idx": r["chunk_idx"],
            "title": r["title"],
            "text": r["text"],
        }
        for r in rows
    ]
    if not rows:
        return chunks, np.zeros((0, 0), dtype=np.float32)
    return chunks, np.vstack([from_blob(r["embedding"]) for r in rows])


# ---------- 직접 구현할 함수 ----------

def cosine_similarity(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """query 벡터 하나와 matrix의 각 행 사이의 코사인 유사도를 한 번에 계산한다.

    입력   query   shape (dim,)
           matrix  shape (n, dim)   chunk n개의 벡터를 한 줄씩 쌓은 행렬
    출력   shape (n,)               각 값은 -1에서 1 사이

    공식   cos(a, b) = (a · b) / (|a| * |b|)

    힌트
        - matrix @ query는 각 행과 query의 내적을 한 번에 구한다. 결과 shape은 (n,)이다.
        - np.linalg.norm(query)는 query의 길이(스칼라)를,
          np.linalg.norm(matrix, axis=1)은 각 행의 길이(shape (n,))를 구한다.
        - 길이가 0인 벡터가 있으면 0으로 나누게 된다. 그 자리는 0점으로 처리한다.
          (np.where를 쓰거나, 분모에 1e-12 같은 아주 작은 값을 더한다)
        - matrix가 비어 있으면(n=0) 빈 배열을 돌려준다.

    러닝로그에 써 볼 것: Gemini 벡터의 길이가 이미 1이라면 내적과 결과가 같은지 확인해 본다.
    """
    # TODO: 구현
    # 1. matrix가 비어있다면(행 개수 n이 0이면) 빈 1차원 numpy 배열 반환
    if matrix.size == 0:
        return np.array([], dtype=np.float32)
    
    # 2. 행렬 곱(@)을 사용해 matrix의 모든 행과 query 벡터의 내적(분자)을 한 번에 구함
    dot_products = matrix @ query

    # 3. matrix 각 행의 길이(axis=1)와 query의 길이를 각각 구해서 곱함. (분모)
    norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query)
    
    # 4. 분모가 0인 위치는 0.0으로 채우고, 0이 아닌 위치는 (분자 / 분모)로 계산한 배열을 반환함.
    with np.errstate(divide="ignore", invalid="ignore"): # RuntimeWarning 제거
        return np.where(norms == 0, 0.0, dot_products / norms)



def save_chunks(
    conn: sqlite3.Connection,
    chunks: list[dict],
    vectors: np.ndarray,
    model: str,
) -> int:
    """chunk와 벡터를 chunks 테이블에 저장하고, 저장한 개수를 돌려준다. commit은 호출하는 쪽에서 한다.

    - chunks[i]와 vectors[i]가 한 쌍이다. 두 개수가 다르면 ValueError를 낸다.
    - 저장하기 전에 같은 post_id의 기존 chunk를 먼저 지운다.
      글이 바뀌면 chunk 개수도 달라질 수 있어서, 기존 행을 고치지 않고 지운 뒤 다시 넣는다.
      (러닝로그 질문 2번)

    힌트
        - 지울 post_id 목록은 {c["post_id"] for c in chunks}로 모은다.
        - 지우기: DELETE FROM chunks WHERE post_id = ?
        - 넣기:   INSERT INTO chunks (post_id, chunk_idx, title, text, embedding, model)
                  VALUES (?, ?, ?, ?, ?, ?)
                  embedding 자리에는 to_blob(vectors[i])를 넣는다.
    """
    # TODO: 구현
    if len(chunks) != len(vectors):
        raise ValueError(f"chunks와 vectors의 개수가 다릅니다: {len(chunks)} != {len(vectors)}")

    post_ids = {c["post_id"] for c in chunks}
    for pid in post_ids:
        conn.execute("DELETE FROM chunks WHERE post_id = ?", (pid,))

    for i, chunk in enumerate(chunks):
        conn.execute(
            """
            INSERT INTO chunks (post_id, chunk_idx, title, text, embedding, model)
            VALUES (?, ?, ?, ?, ?, ?)
            """, 
            (
                chunk["post_id"],
                chunk["chunk_idx"],
                chunk["title"],
                chunk["text"],
                to_blob(vectors[i]),
                model,
            ),
        )
        
    return len(chunks)
    
def index_posts(
    conn: sqlite3.Connection,
    embedder: Embedder,
    post_ids: list[int] | None = None,
) -> int:
    """게시글을 chunk로 나누고, 임베딩한 뒤, 저장하는 과정을 한 번에 실행한다.
    저장한 chunk 수를 돌려주며, commit은 호출하는 쪽에서 한다.

    post_ids가 None이면 전체 게시글을, 값이 있으면 그 게시글들만 다시 색인한다.

    힌트 (세 줄 정도면 된다)
        1. chunks = build_chunks(conn, post_ids=post_ids)
        2. vectors = embedder.embed([c["text"] for c in chunks], task="document")
        3. save_chunks(conn, chunks, vectors, embedder.model)
        - chunk가 0개면 임베딩 API를 부르지 말고 바로 0을 돌려준다. (무료 한도를 아끼기 위해)
    """
    # TODO: 구현
    chunks = build_chunks(conn, post_ids=post_ids)

    if len(chunks) == 0:
        return 0
    
    vectors = embedder.embed([c["text"] for c in chunks], task="document")
    return save_chunks(conn, chunks, vectors, embedder.model)


# ---------- Day 3 ----------

def search(
    conn: sqlite3.Connection,
    query_vec: np.ndarray,
    model: str,
    k: int = 3,
    max_per_post: int = 1,
) -> list[dict]:
    """질문 벡터와 가장 비슷한 chunk k개를 점수가 높은 순으로 돌려준다.

    출력   load_chunks의 chunk dict에 "score"(float)를 더한 것의 리스트
           [{"chunk_id", "post_id", "chunk_idx", "title", "text", "score"}, ...]

    규칙
        - model이 같은 chunk만 비교한다. (load_chunks가 이미 걸러 준다)
        - 한 게시글에서는 점수가 높은 chunk를 최대 max_per_post개까지만 남긴다.
          그래야 긴 글 하나가 top-k 자리를 전부 차지하지 않는다. (러닝로그 Day 2 "메타데이터" 2번)
        - max_per_post=1(기본값)이면 게시글당 최고 chunk 하나 → 개선 전과 똑같이 동작한다.
        - k는 "게시글 수"가 아니라 "chunk 수"를 센다.
          예) k=3, max_per_post=2 → [#19 chunk0, #19 chunk1, #21 chunk1]  (#19 chunk2는 3번째 자리를 못 받음)

    왜 바꾸나 (개선 2, 러닝로그 Day 3 "해 본 것" 6번 한계)
        "malloc lab 회고에서 throughput은 어떻게 올렸어?" → #19 chunk 0/1/2가 0.78/0.77/0.75로 전부 기준 통과.
        그런데 게시글당 하나만 남기니 chunk 0(next-fit까지)만 LLM에 넘어가고,
        뒤쪽 segregated list 내용은 답변에 못 들어갔다.
        - 그다음 점수 내림차순으로 정렬해서 앞에서 k개를 자른다.
        - 저장된 chunk가 없으면 빈 리스트를 돌려준다.
        - score는 numpy 타입이 아니라 파이썬 float로 넣는다. (나중에 JSON으로 내보내기 쉽게)

    힌트
        1. chunks, matrix = load_chunks(conn, model)
        2. scores = cosine_similarity(query_vec, matrix)
        3. np.argsort(scores)[::-1] 로 높은 점수부터 훑으면서,
           이미 본 post_id는 건너뛴다. (set 하나면 됨)
        4. 결과가 k개가 되면 멈춘다.
        (개선 2) set은 "봤다/안 봤다"만 기억한다. "몇 개 넣었나"를 기억하려면 dict {post_id: 개수}.
                 dict.get(post_id, 0)으로 아직 없는 글은 0개로 읽을 수 있다.
    """
    # TODO: 개선 2 — seen_posts(set)를 글별 개수 dict로 바꾸고 max_per_post까지 허용
    chunks, matrix = load_chunks(conn, model)

    if not chunks:
        return []

    scores = cosine_similarity(query_vec, matrix)
    # np.argsort(scores)[::-1]  # [1, 3, 0, 2]  → 높은 점수부터
    sorted_indices = np.argsort(scores)[::-1] 


    results = []
    seen_posts_chunk = {}

    for idx in sorted_indices:
        chunk = chunks[idx]
        post_id = chunk["post_id"]

        if post_id in seen_posts_chunk and seen_posts_chunk[post_id] >= max_per_post:
            continue

        seen_posts_chunk[post_id] = seen_posts_chunk.setdefault(post_id, 0) + 1

        # 원본 딕셔너리 보호를 위해 복사 후 float 변환된 score 추가
        item = dict(chunk)
        item["score"] = float(scores[idx])
        results.append(item)

        if len(results) == k:
            break

    return results