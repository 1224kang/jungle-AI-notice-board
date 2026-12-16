# RAG 7단계: 조립 (질문 하나가 들어와서 답변이 나갈 때까지)
#
# [먼저 알아 둘 것] 이 파일에는 새로운 개념이 없어요. 지금까지 만든 부품을 순서대로 부르기만 해요.
#
#   POST /api/rag/ask {"question": "최종 발표 어디서 해?"}
#     │
#     ├─ ① sync_chunk_embeddings   새 글·바뀐 글만 임베딩해서 저장   (store.py)
#     ├─ ② load_index              저장된 (청크, 벡터) 전부 읽기       (store.py)
#     ├─ ③ embed_query(질문)       질문 → 벡터                         (embedding/embedding.py)
#     ├─ ④ search                  비슷한 청크 TOP_K개                 (search.py)
#     ├─ ⑤ generate_answer         청크 + 질문 → LLM → 답변, 출처 id   (generate.py)
#     └─ ⑥ 출처 검증 → RagRes      프론트가 기대하는 모양으로          (여기)
#     │
#   {"answer": "...", "sources": [{"id": 32, "title": "16주차 ..."}]}

from fastapi import Depends
from sqlalchemy.orm import Session

from app.db import get_db
from app.rag.embedding.embedding import embed_query
from app.rag.generate import generate_answer
from app.rag.search import search
from app.rag.store import load_index, sync_chunk_embeddings
from app.schemas.rag import RagQuestion, RagRes, RagSource

NOT_FOUND = "게시판에서 질문과 관련된 내용을 찾지 못했어요."


class RagService:
    def __init__(self, db: Session):
        self.db = db

    def ask_rag(self, req: RagQuestion) -> RagRes:
        # (BackgroundTasks 5단계) 3·4단계가 끝나면 아래 sync_chunk_embeddings 줄은 필요 없어요.
        # [BG 힌트 5-1] 이 줄과 위의 import(sync_chunk_embeddings)를 지우세요.
        #   임베딩은 글·댓글을 쓸 때 이미 해 뒀으니, 여기서는 읽기(load_index)만 하면 돼요.
        #   sync_chunk_embeddings 함수 자체는 지우지 마세요. scripts/build_rag_index.py가 복구용으로 써요.
        # [BG 힌트 5-2] 생각해 볼 것: 지운 뒤에도 아래 self.db.rollback()이 필요할까요?
        #   (힌트: load_index의 SELECT도 트랜잭션을 열어요)
        # [확인] 새 글을 쓰고 몇 초 뒤에 그 글 내용을 물어보세요. 출처에 그 글이 나오면 성공이에요.
        #
        # ① 새 글이나 댓글이 생겼으면 그 청크만 임베딩해서 저장
        #   (처음 한 번은 scripts/build_rag_index.py로 전부 해 두세요. 여기서 168개를 하면 429가 나요)
        sync_chunk_embeddings(self.db)

        # ② 저장된 (청크, 벡터) 전부 읽기
        index = load_index(self.db)
        if not index:
            return RagRes(answer=NOT_FOUND, sources=[])

        # [힌트 7-1] DB 트랜잭션 정리
        #   여기서부터는 Gemini를 부르느라 몇 초 걸려요. 읽기만 끝났으니 열려 있는 트랜잭션을 닫아 두면,
        #   그동안 DB 연결을 붙잡고 있지 않아요.
        self.db.rollback()

        # ③ 질문 → 벡터. 청크와 "같은 모델, 같은 차원"으로 임베딩해야 비교할 수 있어요
        #   embed_query는 질문 앞에 "task: question answering | query: "를 붙여요 (embedding.py 참고)
        query_vector = embed_query(req.question)

        # ④ 검색. MIN_SCORE를 넘는 청크가 하나도 없으면 LLM을 부르지 않고 바로 "못 찾음"
        #   → 관계없는 질문에 LLM이 지어내는 걸 막고, 사용량도 아껴요
        results = search(query_vector, index)
        if not results:
            return RagRes(answer=NOT_FOUND, sources=[])

        # ⑤ 답변 생성
        generated = generate_answer(req.question, results)

        # ⑥ 출처 검증
        # [힌트 7-2] LLM이 준 source_ids를 그대로 믿지 않아요.
        #   검색 결과에 없던 id(LLM이 지어낸 번호)는 버리고, 같은 글의 청크가 여러 개라 id가 겹치면 한 번만 남겨요.
        #   제목도 LLM이 준 게 아니라 우리 데이터(검색된 청크)에서 가져와요.
        titles = {chunk.post_id: chunk.title for _score, chunk in results}
        source_ids = [post_id for post_id in dict.fromkeys(generated.source_ids) if post_id in titles]
        # dict.fromkeys: 순서는 유지하면서 중복을 없애는 관용구 ([32, 32, 7] → [32, 7])

        return RagRes(
            answer=generated.answer.strip() or NOT_FOUND,
            sources=[RagSource(id=post_id, title=titles[post_id]) for post_id in source_ids],
        )


def rag_service(db: Session = Depends(get_db)) -> RagService:
    return RagService(db)
