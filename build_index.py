"""DB의 게시글 전체를 chunk로 자르고 임베딩해서 chunks 테이블에 저장한다.

사용법:  python seed.py && python build_index.py
(seed.py는 chunks 테이블도 지우므로 seed 후에는 항상 다시 실행)
"""
import config
from db.database import connect, init_db
from services.embeddings import get_embedder
from services.vector_store import index_posts


def main() -> None:
    conn = connect(config.DATABASE_PATH)
    init_db(conn)
    embedder = get_embedder()
    count = index_posts(conn, embedder)
    conn.commit()
    conn.close()
    print(f"색인 완료: chunk {count}개 (모델: {embedder.model}) → {config.DATABASE_PATH}")


if __name__ == "__main__":
    main()
