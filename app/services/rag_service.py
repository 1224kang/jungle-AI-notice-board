from fastapi import Depends
from sqlalchemy.orm import Session

from app.db import get_db
from app.rag.rewrite import search_question
from app.rag.generate import generate_answer
from app.rag.store import load_index, sync_chunk_embeddings
from app.schemas.rag import RagQuestion, RagRes, RagSource

NOT_FOUND = "게시판에서 질문과 관련된 내용을 찾지 못했어요."


class RagService:
    def __init__(self, db: Session):
        self.db = db

    def ask_rag(self, req: RagQuestion) -> RagRes:
        sync_chunk_embeddings(self.db)
        index = load_index(self.db)
        self.db.rollback()  # 외부 API 응답을 기다리기 전에 DB 연결 반환
        results = search_question(req.question, index)
        if not results:
            return RagRes(answer=NOT_FOUND, sources=[])

        generated = generate_answer(req.question, results)

        # 검색된 글과 실제로 인용한 글을 구분한다.
        titles = {chunk.post_id: chunk.title for _score, chunk in results}
        source_ids = [post_id for post_id in dict.fromkeys(generated.source_ids) if post_id in titles]
        # dict.fromkeys: 순서는 유지하면서 중복을 없애는 관용구 ([32, 32, 7] → [32, 7])

        if not generated.answerable or not source_ids or not generated.answer.strip():
            return RagRes(answer=NOT_FOUND, sources=[])
        return RagRes(
            answer=generated.answer.strip(),
            sources=[RagSource(id=post_id, title=titles[post_id]) for post_id in source_ids],
        )


def rag_service(db: Session = Depends(get_db)) -> RagService:
    return RagService(db)
