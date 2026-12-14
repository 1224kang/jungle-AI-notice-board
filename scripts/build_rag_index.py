# 게시글 전체를 미리 임베딩해서 chunk_embeddings 테이블에 저장하는 스크립트
#
# 실행 (프로젝트 루트에서):
#     python -m scripts.build_rag_index
#
# 질문 API(/api/rag/ask)도 요청마다 새 청크만 임베딩하지만, 처음에는 청크가 168개라
# 사용량 제한(429)에 걸려요. 이 스크립트는 429가 나면 1분 기다렸다가 멈춘 곳부터 이어서 해요.
# (store.py의 sync_chunk_embeddings가 묶음마다 commit하니까, 다시 부르면 남은 것만 임베딩해요)

import time

from fastapi import HTTPException

from app.db import Base, SessionLocal, engine
from app.rag.store import sync_chunk_embeddings

WAIT_SECONDS = 60
MAX_TRIES = 10


def build_rag_index() -> None:
    # chunk_embeddings 테이블이 아직 없으면 만든다 (서버를 띄울 때 main.py도 같은 일을 해요)
    Base.metadata.create_all(bind=engine)
    for attempt in range(1, MAX_TRIES + 1):
        try:
            with SessionLocal() as db:
                embedded = sync_chunk_embeddings(db)
            print(f"완료: 이번 실행에서 남은 청크 {embedded}개를 임베딩했어요.")
            return
        except HTTPException as error:
            if error.status_code != 429:
                raise
            print(f"[{attempt}/{MAX_TRIES}] 사용량 한도(429). {WAIT_SECONDS}초 기다렸다 이어서 할게요.")
            time.sleep(WAIT_SECONDS)
    print("여러 번 시도했지만 끝내지 못했어요. 오늘 사용량을 다 썼을 수 있어요.")


if __name__ == "__main__":
    build_rag_index()
