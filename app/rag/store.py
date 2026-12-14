# RAG 4단계: 벡터 저장
#
# [먼저 알아 둘 것] 왜 저장해야 하나?
#   저장하지 않으면 질문이 올 때마다 청크 168개를 전부 다시 임베딩해야 해요.
#   → 느리고, Gemini 사용량 제한(429)에 바로 걸려요. (embedding.py 힌트 3-4에서 확인한 것)
#   한 번 임베딩한 청크는 DB에 저장해 두고, 새 글이나 바뀐 글만 임베딩하면 돼요.
#
# 어디에 저장하나? → chunk_embeddings 테이블 (app/models/models.py의 ChunkEmbeddings)
#   | id | post_id | chunk_num | title | text | text_hash | embedding        |
#   | 1  | 32      | 0         | 16주차 | 제목:… | 3fa2…     | {0.012,-0.034,…} |
#   embedding 칸은 PostgreSQL 배열(double precision[])이에요.
#
#   실제 서비스에서는 보통 pgvector라는 PostgreSQL 확장을 써요. 벡터 전용 타입과 "가장 가까운 벡터 찾기"를
#   SQL로 할 수 있게 해 줘요. 이 컴퓨터의 PostgreSQL에는 pgvector가 설치돼 있지 않아서(직접 확인했어요),
#   여기서는 평범한 배열로 저장하고 유사도 계산은 파이썬(search.py)에서 해요. 청크가 수천 개까지는 이걸로 충분해요.
#
# 이 파일의 함수 3개
#   load_current_chunks     : 지금 DB의 게시글 → 청크 리스트       (1~2단계를 다시 부름)
#   sync_chunk_embeddings   : 테이블을 지금 게시글 상태에 맞춤     ← 핵심
#   load_index              : 테이블 → [(청크, 벡터), ...]         (검색에 넘길 모양)

import hashlib

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.models.models import ChunkEmbeddings, Posts
from app.rag.chunk import RagChunk, document_to_chunks
from app.rag.document import post_to_document
from app.rag.embedding.embedding import BATCH_SIZE, embed_chunks, embedding_input


# ──────────────────────────────────────────────
# 지금 DB의 게시글 → 청크 리스트
# ──────────────────────────────────────────────
# [힌트 4-1] select(Posts)로 게시글을 전부 읽고, post_to_document → document_to_chunks를 차례로 부르면 돼요.
#
# [힌트 4-2] selectinload로 태그와 댓글을 미리 같이 읽어 오세요.
#   post_to_document 안에서 post.tags, post.comments를 꺼내는데,
#   미리 읽어 두지 않으면 게시글 35개마다 쿼리가 2번씩 더 나가요 (N+1 문제).
#   selectinload를 쓰면 "태그 전부", "댓글 전부" 쿼리 2번으로 끝나요.
def load_current_chunks(db: Session) -> list[RagChunk]:
    query = (
        select(Posts)
        .options(selectinload(Posts.tags), selectinload(Posts.comments))
        .order_by(Posts.id)
    )
    return [
        chunk
        for post in db.scalars(query)
        for chunk in document_to_chunks(post_to_document(post))
    ]


# [힌트 4-3] 글이 바뀌었는지 어떻게 알까?
#   저장된 글 전체를 비교해도 되지만, 보통은 글의 "지문"(해시)을 저장해 두고 지문끼리 비교해요.
#   sha256은 같은 글이면 항상 같은 64글자, 한 글자만 달라도 완전히 다른 64글자가 나와요.
#   임베딩할 때 실제로 보낸 글(embedding_input: 제목을 붙인 글)로 지문을 만들어야,
#   "보낸 글이 바뀌면 다시 임베딩"이 정확히 맞아요.
def text_hash(chunk: RagChunk) -> str:
    return hashlib.sha256(embedding_input(chunk).encode("utf-8")).hexdigest()


# ──────────────────────────────────────────────
# 테이블을 지금 게시글 상태에 맞추기 (핵심)
# ──────────────────────────────────────────────
# 청크 하나를 (post_id, chunk_num)으로 구분해요. 지금 청크와 저장된 행을 비교하면 경우가 셋이에요.
#
#   | 지금 청크 | 저장된 행 | 할 일                                   | 언제 생기나              |
#   |-----------|-----------|-----------------------------------------|--------------------------|
#   | 있음      | 없음      | 임베딩해서 새로 저장                    | 새 글, 글이 길어짐       |
#   | 있음      | 있음      | 지문이 같으면 그대로, 다르면 다시 임베딩 | 댓글이 달림 (내용 바뀜)  |
#   | 없음      | 있음      | 행 삭제                                 | 글이 짧아짐              |
#
# [힌트 4-4] 두 쪽을 {(post_id, chunk_num): ...} dict로 만들어 두면 "있음/없음"을 `in`으로 바로 확인할 수 있어요.
#
# [힌트 4-5] 임베딩은 BATCH_SIZE(20)개씩 하고, 묶음 하나가 끝날 때마다 commit하세요.
#   이유: 중간에 429(사용량 초과)가 나도, 그 전까지 임베딩한 건 DB에 남아요.
#   다시 실행하면 "저장된 행 있음 + 지문 같음"이 돼서 건너뛰니까, 멈춘 곳부터 이어서 하게 돼요.
#
# 돌려주는 값: 이번에 새로 임베딩한 청크 개수 (확인용)
def sync_chunk_embeddings(db: Session) -> int:
    current = {(chunk.post_id, chunk.chunk_num): chunk for chunk in load_current_chunks(db)}
    stored = {(row.post_id, row.chunk_num): row for row in db.scalars(select(ChunkEmbeddings))}

    # ① 지금은 없는 청크의 행 삭제
    for key, row in stored.items():
        if key not in current:
            db.delete(row)

    # ② 새로 임베딩할 청크 고르기: 저장된 행이 없거나, 지문이 다르거나
    todo = [
        chunk
        for key, chunk in current.items()
        if key not in stored or stored[key].text_hash != text_hash(chunk)
    ]
    db.commit()

    # ③ BATCH_SIZE개씩 임베딩하고 저장. 묶음마다 commit
    for i in range(0, len(todo), BATCH_SIZE):
        for chunk, vector in embed_chunks(todo[i:i + BATCH_SIZE]):
            row = stored.get((chunk.post_id, chunk.chunk_num))
            if row is None:
                row = ChunkEmbeddings(post_id=chunk.post_id, chunk_num=chunk.chunk_num)
                db.add(row)
            row.title = chunk.title
            row.text = chunk.chunk
            row.text_hash = text_hash(chunk)
            row.embedding = vector
        db.commit()

    return len(todo)


# ──────────────────────────────────────────────
# 테이블 → [(청크, 벡터), ...]
# ──────────────────────────────────────────────
# [힌트 4-6] embed_chunks와 같은 모양으로 돌려주면, 검색(search.py)은 벡터가 어디서 왔는지 몰라도 돼요.
#   (방금 임베딩했든 DB에서 읽었든 똑같이 [(청크, 벡터), ...])
def load_index(db: Session) -> list[tuple[RagChunk, list[float]]]:
    rows = db.scalars(select(ChunkEmbeddings).order_by(ChunkEmbeddings.post_id, ChunkEmbeddings.chunk_num))
    return [
        (RagChunk(post_id=row.post_id, title=row.title, chunk=row.text, chunk_num=row.chunk_num), list(row.embedding))
        for row in rows
    ]


# [확인 방법]
#   처음 한 번은 scripts/build_rag_index.py로 전부 임베딩해 두세요 (429가 나면 1분 기다렸다 이어서 해요):
#       python -m scripts.build_rag_index
#   그다음 psql에서:
#       SELECT post_id, chunk_num, left(text, 30), array_length(embedding, 1) FROM chunk_embeddings ORDER BY post_id, chunk_num LIMIT 10;
#   array_length가 768이면 벡터가 제대로 저장된 거예요.
#   다시 실행하면 "새로 임베딩한 청크 0개"가 나와야 해요. (이미 다 저장돼 있으니까)
