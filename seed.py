"""seed/posts.json을 DB에 넣는다.

주의: 실행할 때마다 기존 테이블을 지우고 새로 만든다. (chunks 포함 → 이후 build_index.py 다시 실행)
사용법: python seed.py
"""
import json
from pathlib import Path

import config
from db import posts_repo as repo
from db.database import connect, init_db

SEED_FILE = Path(__file__).resolve().parent / "seed" / "posts.json"


def load_seed() -> list[dict]:
    return json.loads(SEED_FILE.read_text(encoding="utf-8"))


def insert_posts(conn, posts: list[dict]) -> int:
    """게시글과 댓글을 넣고 댓글 수를 돌려준다. commit은 호출하는 쪽에서 한다."""
    comment_count = 0
    for p in posts:
        post_id = repo.create_post(
            conn, p["title"], p["body"], p["author"], p["tags"], created_at=p["created_at"]
        )
        for c in p.get("comments", []):
            repo.add_comment(conn, post_id, c["author"], c["body"], created_at=c["created_at"])
            comment_count += 1
    return comment_count


def main() -> None:
    posts = load_seed()
    conn = connect(config.DATABASE_PATH)
    init_db(conn, reset=True)
    comment_count = insert_posts(conn, posts)
    conn.commit()
    conn.close()
    print(f"seed 완료: 게시글 {len(posts)}개, 댓글 {comment_count}개 → {config.DATABASE_PATH}")


if __name__ == "__main__":
    main()
